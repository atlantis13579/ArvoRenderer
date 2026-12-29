"""Compile handwritten native shaders and embed bytecode; never translate algorithms."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import struct
import hashlib
import json
import os
import re
import time
from pathlib import Path
import subprocess


class ShaderCache:
    """Cache successful native compilations using compiler-reported dependencies."""

    def __init__(self, args):
        self.digests = {}
        compiler = (args.nvcc if args.backend == 'cuda' else args.dxc).resolve()
        # Commands, compiler binaries and transitive source dependencies fully
        # describe native bytecode. Adding a DXR program to this script must not
        # invalidate unrelated Compute/CUDA programs with identical commands.
        tools = {compiler}
        names = ('dxcompiler.dll', 'dxil.dll') if args.backend != 'cuda' else ('cudafe++.exe', 'ptxas.exe')
        for name in names:
            candidate = compiler.parent / name
            if candidate.is_file():
                tools.add(candidate)
        if args.backend == 'cuda':
            toolkit = compiler.parent.parent
            for folder in (toolkit / 'nvvm/bin', toolkit / 'nvvm/libdevice'):
                if folder.is_dir():
                    tools.update(path for path in folder.iterdir() if path.is_file())
            if args.host_compiler:
                tools.add(args.host_compiler.resolve())
                frontend = args.host_compiler.parent / 'c1xx.dll'
                if frontend.is_file():
                    tools.add(frontend.resolve())
        environment_names = ('PATH', 'INCLUDE', 'CPATH', 'CPLUS_INCLUDE_PATH', 'CUDA_PATH',
                             'NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS', 'NVCC_CCBIN', 'CL', '_CL_')
        folder = {'compute': 'Compute', 'cuda': 'CUDA', 'dxr': 'DXR'}[args.backend]
        shader_sources = args.root / 'Src/RayTracer/Backends' / folder
        self.identity = {
            'tools': {str(path): self.digest(path) for path in sorted(tools)},
            'environment': {name: os.environ.get(name, '') for name in environment_names},
            # These commands search the native source folder and compiler includes.
            # New local headers can shadow an SDK include; unrelated C++ files cannot.
            'source_names': sorted(str(path.relative_to(args.root)) for path in shader_sources.rglob('*')
                                   if path.is_file()),
        }

    def digest(self, path):
        path = Path(path).resolve()
        information = path.stat()
        key = (str(path), information.st_mtime_ns, information.st_size)
        if key not in self.digests:
            value = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    value.update(block)
            self.digests[key] = value.hexdigest()
        return self.digests[key]

    @staticmethod
    def dependencies(path):
        # Both DXC and NVCC write make-style dependencies. Preserve native
        # Windows separators while decoding escaped whitespace and continuations.
        text = re.sub(r'\\\r?\n', ' ', path.read_text(encoding='utf-8-sig'))
        separator = re.search(r':\s', text)
        if separator is None:
            raise ValueError('Missing dependency target')
        text = text[separator.end():]
        words, word = [], []
        index = 0
        while index < len(text):
            character = text[index]
            if character == '\\' and index + 1 < len(text) and (text[index + 1].isspace() or text[index + 1] in '\\#$:'):
                index += 1
                word.append(text[index])
            elif character == '$' and index + 1 < len(text) and text[index + 1] == '$':
                index += 1
                word.append('$')
            elif character.isspace():
                if word:
                    words.append(''.join(word))
                    word = []
            else:
                word.append(character)
            index += 1
        if word:
            words.append(''.join(word))
        if not words:
            raise ValueError('Empty compiler dependency list')
        return sorted({Path(word).resolve() for word in words})

    @staticmethod
    def directories(paths):
        return {str(parent): sorted(child.name for child in parent.iterdir())
                for parent in sorted({path.parent for path in paths})}

    def matches(self, binary, command):
        try:
            manifest = json.loads(binary.with_suffix(binary.suffix + '.json').read_text(encoding='utf-8'))
            # Migrate manifests that also hashed this orchestration script. All
            # compiler/source/command/output checks below still apply.
            manifest['identity']['tools'].pop(str(Path(__file__).resolve()), None)
            if manifest['identity'] != self.identity or manifest['command'] != command:
                return False
            paths = [Path(name) for name in manifest['dependencies']]
            # Removed non-dependency files cannot shadow a resolved include.
            # Additions still invalidate; a removed actual dependency fails its
            # digest check below. This avoids rebuilding after temporary headers.
            directories = self.directories(paths)
            unchanged_search = all(set(names).issubset(manifest['directories'][folder])
                                   for folder, names in directories.items())
            if unchanged_search and directories != manifest['directories']:
                # Presence tests can observe an unlisted, never-included header.
                # Retain the conservative check for sources using those probes.
                for path in paths:
                    source = path.read_bytes()
                    if b'__has_include' in source or b'__has_embed' in source:
                        return False
            return (unchanged_search
                    and manifest['binary'] == self.digest(binary)
                    and all(manifest['dependencies'][str(path)] == self.digest(path) for path in paths))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False

    def remember(self, binary, command, dependency_file, started):
        try:
            paths = self.dependencies(dependency_file)
            if any(path.stat().st_mtime_ns > started for path in paths):
                return
            manifest = {'identity': self.identity, 'command': command,
                        'dependencies': {str(path): self.digest(path) for path in paths},
                        'directories': self.directories(paths), 'binary': self.digest(binary)}
            destination = binary.with_suffix(binary.suffix + '.json')
            temporary = destination.with_suffix(destination.suffix + '.tmp')
            temporary.write_text(json.dumps(manifest, sort_keys=True), encoding='utf-8')
            temporary.replace(destination)
        except (OSError, ValueError):
            # A missing/unreadable dependency disables reuse, never compilation.
            try:
                binary.with_suffix(binary.suffix + '.json').unlink(missing_ok=True)
            except OSError:
                pass


def embed(output, machine, programs):
    """Emit one read-only COFF section and C declarations for the Windows linker."""
    architectures = {'x64': 0x8664, 'arm64': 0xaa64, 'x86': 0x14c}
    header = ['#pragma once', '// Generated by Build/CompileShaders.py.',
              'namespace Arvo::RayTracing::Detail', '{']
    data, symbols, names = bytearray(), bytearray(), bytearray()
    for symbol, binary in programs:
        payload = binary.read_bytes()
        if binary.suffix == '.ptx':
            # The CUDA driver consumes a terminated PTX string.
            payload += b'\0'
        header.append(f'extern "C" const unsigned char {symbol}[{len(payload)}];')
        data.extend(bytes(-len(data) % 16))
        # IMAGE_SYMBOL: long name, value, section 1, untyped external, no auxiliaries.
        symbols.extend(struct.pack('<IIIhHBB', 0, 4 + len(names), len(data), 1, 0, 2, 0))
        names.extend((('_' if machine == 'x86' else '') + symbol).encode('ascii') + b'\0')
        data.extend(payload)
    header.append('}')
    # IMAGE_FILE_HEADER followed by IMAGE_SECTION_HEADER. No relocations or timestamps.
    begin = 20 + 40
    obj = output.with_suffix('.obj')
    with obj.with_suffix('.obj.tmp').open('wb') as stream:
        stream.write(struct.pack('<HHIIIHH', architectures[machine], 1, 0,
                                 begin + len(data), len(programs), 0, 0))
        stream.write(struct.pack('<8sIIIIIIHHI', b'.rdata', 0, 0, len(data), begin,
                                 0, 0, 0, 0, 0x40500040))  # Readable, aligned to 16, initialized data.
        stream.write(data)
        stream.write(symbols)
        stream.write(struct.pack('<I', 4 + len(names)))
        stream.write(names)
    temporary = output.with_suffix('.h.tmp')
    temporary.write_text('\n'.join(header) + '\n', encoding='utf-8')
    obj.with_suffix('.obj.tmp').replace(obj)
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('compute', 'cuda', 'dxr'), default='compute')
    parser.add_argument('--dxc', type=Path)
    parser.add_argument('--nvcc', type=Path)
    parser.add_argument('--optix-include', type=Path)
    parser.add_argument('--host-compiler', type=Path)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--machine', choices=('x64', 'x86', 'arm64'), default='x64')
    parser.add_argument('--jobs', type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.output = args.output.resolve()
    compute_programs = (
        ('ComputeMicropolygonRootSignature', 'MicropolygonRootSignature.hlsl', 'ArvoComputeMicropolygonRootSignature'),
        ('ComputeMicropolygonDxil', 'MicropolygonDicing.hlsl', 'DiceMicropolygons'),
        ('ComputeRootSignature', 'RootSignature.hlsl', 'ArvoComputeRootSignature'),
        ('ComputeSpectralRootSignature', 'SpectralRootSignature.hlsl', 'ArvoComputeSpectralRootSignature'),
        ('ComputeSpectralResponseDxil', 'SpectralPrepare.hlsl', 'SpectralPrepareResponse'),
        ('ComputeSpectralPaletteDxil', 'SpectralPrepare.hlsl', 'SpectralPreparePalette'),
        ('ComputeClearPixelsDxil', 'Film.hlsl', 'ClearPixelsKernel'),
        ('ComputeClearStatisticsDxil', 'Film.hlsl', 'ClearStatisticsKernel'),
        ('ComputeResolvePixelsDxil', 'Film.hlsl', 'ResolvePixelsKernel'),
        ('ComputeWhittedDxil', 'Whitted.hlsl', 'TracePixelsKernel'),
        ('ComputePathTracingDxil', 'PathTracing.hlsl', 'TracePixelsKernel'),
        ('ComputeDistributedRayDxil', 'DistributedRayTracing.hlsl', 'TracePixelsKernel'),
        ('ComputeQueryRaysDxil', 'Whitted.hlsl', 'QueryRaysKernel'),
        ('ComputeBidirectionalRootSignature', 'BidirectionalRootSignature.hlsl', 'ArvoComputeBidirectionalRootSignature'),
        ('ComputeBidirectionalPairsDxil', 'BidirectionalPathTracing.hlsl', 'BidirectionalPairsKernel'),
        ('ComputeBidirectionalClearDxil', 'BidirectionalPathTracing.hlsl', 'BidirectionalClearKernel'),
        ('ComputeBidirectionalCommitDxil', 'BidirectionalPathTracing.hlsl', 'BidirectionalCommitKernel'),
        ('ComputeMetropolisRootSignature', 'MetropolisRootSignature.hlsl', 'ArvoComputeMetropolisRootSignature'),
        ('ComputeMetropolisBootstrapDxil', 'MetropolisLightTransport.hlsl', 'MetropolisBootstrapKernel'),
        ('ComputeMetropolisDistributionDxil', 'MetropolisLightTransport.hlsl', 'MetropolisDistributionKernel'),
        ('ComputeMetropolisInitializeDxil', 'MetropolisLightTransport.hlsl', 'MetropolisInitializeKernel'),
        ('ComputeMetropolisMutateDxil', 'MetropolisLightTransport.hlsl', 'MetropolisMutateKernel'),
        ('ComputeMetropolisClearDxil', 'MetropolisLightTransport.hlsl', 'MetropolisClearKernel'),
        ('ComputeMetropolisCommitDxil', 'MetropolisLightTransport.hlsl', 'MetropolisCommitKernel'),
        ('ComputePpmRootSignature', 'ProgressivePhotonRootSignature.hlsl', 'ArvoComputePpmRootSignature'),
        ('ComputePpmClearDxil', 'ProgressivePhotonMapping.hlsl', 'PpmClearKernel'),
        ('ComputePpmInitializeDxil', 'ProgressivePhotonMapping.hlsl', 'PpmInitializeKernel'),
        ('ComputePpmCameraDxil', 'ProgressivePhotonMapping.hlsl', 'PpmCameraKernel'),
        ('ComputePpmEmitDxil', 'ProgressivePhotonMapping.hlsl', 'PpmEmitKernel'),
        ('ComputePpmIndexDxil', 'ProgressivePhotonMapping.hlsl', 'PpmIndexKernel'),
        ('ComputePpmGatherDxil', 'ProgressivePhotonMapping.hlsl', 'PpmGatherKernel'),
        ('ComputePpmUpdateDxil', 'ProgressivePhotonMapping.hlsl', 'PpmUpdateKernel'),
        ('ComputePhotonRootSignature', 'PhotonRootSignature.hlsl', 'ArvoComputePhotonRootSignature'),
        ('ComputePhotonClearDxil', 'PhotonMapping.hlsl', 'PhotonClearKernel'),
        ('ComputePhotonEmitDxil', 'PhotonMapping.hlsl', 'PhotonEmitKernel'),
        ('ComputePhotonIndexDxil', 'PhotonMapping.hlsl', 'PhotonIndexKernel'),
        ('ComputePhotonCameraDxil', 'PhotonMapping.hlsl', 'PhotonCameraKernel'),
        ('ComputeVcmRootSignature', 'VertexConnectionMergingRootSignature.hlsl', 'ArvoComputeVcmRootSignature'),
        ('ComputeVcmCameraWalksDxil', 'VertexConnectionMerging.hlsl', 'VcmTraceCameraPaths'),
        ('ComputeVcmLightWalksDxil', 'VertexConnectionMerging.hlsl', 'VcmTraceLightPaths'),
        ('ComputeVcmCouplingsDxil', 'VertexConnectionMerging.hlsl', 'VcmEvaluateCouplings'),
        ('ComputeVcmInitializeDxil', 'VertexConnectionMerging.hlsl', 'VcmInitializeFrame'),
        ('ComputeVcmBuildGridDxil', 'VertexConnectionMerging.hlsl', 'VcmBuildGrid'),
        ('ComputeVcmSortIndexDxil', 'VertexConnectionMerging.hlsl', 'VcmSortIndex'),
        ('ComputeVcmCameraEstimateDxil', 'VertexConnectionMerging.hlsl', 'VcmEvaluateCameraFrame'),
        ('ComputeVcmCameraMergeDxil', 'VertexConnectionMerging.hlsl', 'VcmEvaluateCameraMerges'),
        ('ComputeVcmSplatEstimateDxil', 'VertexConnectionMerging.hlsl', 'VcmEvaluateSplats'),
        ('ComputeVcmCommitDxil', 'VertexConnectionMerging.hlsl', 'VcmCommitFrame'),
        ('ComputePointGiRootSignature', 'PointGiRootSignature.hlsl', 'ArvoComputePointGiRootSignature'),
        ('ComputePointGiInitializeDxil', 'PointBasedGlobalIllumination.hlsl', 'PointGiInitialize'),
        ('ComputePointGiBakeDxil', 'PointBasedGlobalIllumination.hlsl', 'PointGiBake'),
        ('ComputePointGiCameraDxil', 'PointBasedGlobalIllumination.hlsl', 'PointGiCamera'),
        ('ComputeSpatialDenoiseRootSignature', 'SpatialDenoiseRootSignature.hlsl', 'ArvoComputeSpatialDenoiseRootSignature'),
        ('ComputeSpatialDenoiseDxil', 'SpatialDenoise.hlsl', 'SpatialDenoise'),
        ('ComputeAdaptiveDenoiseRootSignature', 'AdaptiveDenoiseRootSignature.hlsl', 'ArvoComputeAdaptiveDenoiseRootSignature'),
        ('ComputeAdaptiveDenoiseDxil', 'AdaptiveDenoise.hlsl', 'AdaptiveDenoiseMain'),
        ('ComputeGeometryGuidesRootSignature', 'GeometryGuidesRootSignature.hlsl', 'ArvoComputeGeometryGuidesRootSignature'),
        ('ComputeGenerateGeometryGuideRaysDxil', 'GeometryGuides.hlsl', 'GenerateGeometryGuideRays'),
        ('ComputeResolveGeometryGuideHitsDxil', 'GeometryGuides.hlsl', 'ResolveGeometryGuideHits'),
        ('ComputeTemporalDenoiseRootSignature', 'TemporalDenoiseRootSignature.hlsl', 'ArvoComputeTemporalDenoiseRootSignature'),
        ('ComputeTemporalDenoiseDxil', 'TemporalDenoise.hlsl', 'TemporalDenoise'),
    )
    cuda_transport = (
        ('CudaWhittedPtx', 'Whitted.cu', None),
        ('CudaPathTracingPtx', 'PathTracing.cu', None),
        ('CudaDistributedRayPtx', 'DistributedRayTracing.cu', None),
        ('CudaBidirectionalPtx', 'BidirectionalPathTracing.cu', None),
        ('CudaMetropolisPtx', 'MetropolisLightTransport.cu', None),
        ('CudaPhotonPtx', 'PhotonMapping.cu', None),
        ('CudaProgressivePhotonPtx', 'ProgressivePhotonMapping.cu', None),
        ('CudaVcmPtx', 'VertexConnectionMerging.cu', None),
        ('CudaPointGiPtx', 'PointBasedGlobalIllumination.cu', None),
    )
    cuda_programs = (
        ('CudaMicropolygonPtx', 'MicropolygonDicing.cu', None),
        ('CudaSpectralPreparePtx', 'SpectralPrepare.cu', None),
        *cuda_transport,
        ('CudaSpatialDenoisePtx', 'SpatialDenoise.cu', None),
        ('CudaAdaptiveDenoisePtx', 'AdaptiveDenoise.cu', None),
        ('CudaGeometryGuidesPtx', 'GeometryGuides.cu', None),
        ('CudaTemporalDenoisePtx', 'TemporalDenoise.cu', None),
        ('CudaFilmPtx', 'Film.cu', None),
    )
    if args.optix_include:
        cuda_programs += tuple(('Optix' + symbol[4:], filename, None)
                               for symbol, filename, _ in cuda_transport)
    dxr_programs = (
        ('DxrMicropolygonRootSignature', 'MicropolygonRootSignature.hlsl', 'ArvoDxrMicropolygonRootSignature'),
        ('DxrMicropolygonDxil', 'MicropolygonDicing.hlsl', None),
        ('DxrRootSignature', 'RootSignature.hlsl', 'ArvoDxrRootSignature'),
        ('DxrSpectralRootSignature', 'SpectralRootSignature.hlsl', 'ArvoDxrSpectralRootSignature'),
        ('DxrSpectralPrepareDxil', 'SpectralPrepare.hlsl', None),
        ('DxrWhittedDxil', 'Whitted.hlsl', None),
        ('DxrPreviewDxil', 'InteractivePreview.hlsl', None),
        ('DxrPathTracingDxil', 'PathTracing.hlsl', None),
        ('DxrDistributedRayDxil', 'DistributedRayTracing.hlsl', None),
        ('DxrRayQueriesDxil', 'QueryRays.hlsl', None),
        ('DxrBidirectionalDxil', 'BidirectionalPathTracing.hlsl', None),
        ('DxrMetropolisRootSignature', 'MetropolisRootSignature.hlsl', 'ArvoDxrMetropolisRootSignature'),
        ('DxrMetropolisDxil', 'MetropolisLightTransport.hlsl', None),
        ('DxrPhotonRootSignature', 'PhotonRootSignature.hlsl', 'ArvoDxrPhotonRootSignature'),
        ('DxrPhotonDxil', 'PhotonMapping.hlsl', None),
        ('DxrPpmRootSignature', 'ProgressivePhotonRootSignature.hlsl', 'ArvoDxrPpmRootSignature'),
        ('DxrPpmDxil', 'ProgressivePhotonMapping.hlsl', None),
        ('DxrVcmRootSignature', 'VertexConnectionMergingRootSignature.hlsl', 'ArvoDxrVcmRootSignature'),
        ('DxrVcmDxil', 'VertexConnectionMerging.hlsl', None),
        ('DxrPointGiRootSignature', 'PointGiRootSignature.hlsl', 'ArvoDxrPointGiRootSignature'),
        ('DxrPointGiDxil', 'PointBasedGlobalIllumination.hlsl', None),
        ('DxrSpatialDenoiseRootSignature', 'SpatialDenoiseRootSignature.hlsl', 'ArvoDxrSpatialDenoiseRootSignature'),
        ('DxrSpatialDenoiseDxil', 'SpatialDenoise.hlsl', None),
        ('DxrAdaptiveDenoiseRootSignature', 'AdaptiveDenoiseRootSignature.hlsl', 'ArvoDxrAdaptiveDenoiseRootSignature'),
        ('DxrAdaptiveDenoiseDxil', 'AdaptiveDenoise.hlsl', None),
        ('DxrGeometryGuidesRootSignature', 'GeometryGuidesRootSignature.hlsl', 'ArvoDxrGeometryGuidesRootSignature'),
        ('DxrGeometryGuidesDxil', 'GeometryGuides.hlsl', None),
        ('DxrTemporalDenoiseRootSignature', 'TemporalDenoiseRootSignature.hlsl', 'ArvoDxrTemporalDenoiseRootSignature'),
        ('DxrTemporalDenoiseDxil', 'TemporalDenoise.hlsl', None),
    )
    programs = {'compute': compute_programs, 'cuda': cuda_programs, 'dxr': dxr_programs}[args.backend]
    folder = {'compute': 'Compute', 'cuda': 'CUDA', 'dxr': 'DXR'}[args.backend]
    shader_root = args.root / 'Src/RayTracer/Backends' / folder
    cuda = args.backend == 'cuda'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if (cuda and args.nvcc is None) or (not cuda and args.dxc is None):
        parser.error('--nvcc is required for CUDA; --dxc is required for HLSL')
    cache = ShaderCache(args)

    def compile_one(program):
        symbol, filename, entry = program
        binary = args.output.parent / (symbol + ('.ptx' if cuda else '.dxil'))
        if not cuda:
            if args.dxc is None:
                parser.error('--dxc is required for HLSL shaders')
            profile = 'lib_6_3' if args.backend == 'dxr' else 'cs_6_0'
            if filename.endswith('RootSignature.hlsl'):
                profile = 'rootsig_1_0'
            command = [str(args.dxc), '-T', profile, '-HV', '2021', '-O3', '-Ges',
                       '-Fo', str(binary), str(shader_root / filename)]
            if entry:
                command += ['-E', entry]
            if filename == 'VertexConnectionMerging.hlsl':
                # Preserve cancellation of common log-density factors in VCM MIS.
                command += ['-Gis', '-WX']
        else:
            if args.nvcc is None:
                parser.error('--nvcc is required for CUDA kernels')
            command = [str(args.nvcc), '--ptx', '--std=c++17', '-O3',
                       '--gpu-architecture=compute_75', '-o', str(binary), str(shader_root / filename)]
            if symbol.startswith('Optix'):
                command += ['-DARVO_OPTIX', '--keep-device-functions', '-I', str(args.optix_include)]
            if args.host_compiler:
                command += ['--compiler-bindir', str(args.host_compiler.parent)]
        dependency_file = binary.with_suffix(binary.suffix + '.d')
        dependency_command = command + ['-MD', '-MF', str(dependency_file)]
        if cuda:
            # NVCC's -MD compiles and emits dependencies in the same invocation.
            command = dependency_command
        reused = cache.matches(binary, command)
        started = time.time_ns()
        print(('Reusing ' if reused else 'Compiling ') + symbol, flush=True)
        if not reused:
            # A dependency-only invocation must never accept an old bytecode file.
            binary.unlink(missing_ok=True)
            subprocess.run(command, check=True)
            if not binary.is_file():
                raise RuntimeError('Compiler did not create bytecode: ' + symbol)
            if not cuda:
                # DXC's -MD emits only dependencies, so run it after compilation.
                subprocess.run(dependency_command, check=True)
        if args.backend == 'compute' and not filename.endswith('RootSignature.hlsl'):
            # Verify the exact production binding blob without creating a device.
            # HLSL compilation alone does not catch an oversized/incompatible root.
            signature = {
                'MicropolygonDicing.hlsl': 'ComputeMicropolygonRootSignature.dxil',
                'SpectralPrepare.hlsl': 'ComputeSpectralRootSignature.dxil',
                'BidirectionalPathTracing.hlsl': 'ComputeBidirectionalRootSignature.dxil',
                'MetropolisLightTransport.hlsl': 'ComputeMetropolisRootSignature.dxil',
                'PhotonMapping.hlsl': 'ComputePhotonRootSignature.dxil',
                'ProgressivePhotonMapping.hlsl': 'ComputePpmRootSignature.dxil',
                'VertexConnectionMerging.hlsl': 'ComputeVcmRootSignature.dxil',
                'PointBasedGlobalIllumination.hlsl': 'ComputePointGiRootSignature.dxil',
                'SpatialDenoise.hlsl': 'ComputeSpatialDenoiseRootSignature.dxil',
                'AdaptiveDenoise.hlsl': 'ComputeAdaptiveDenoiseRootSignature.dxil',
                'GeometryGuides.hlsl': 'ComputeGeometryGuidesRootSignature.dxil',
                'TemporalDenoise.hlsl': 'ComputeTemporalDenoiseRootSignature.dxil',
            }.get(filename, 'ComputeRootSignature.dxil')
            subprocess.run([str(args.dxc), '-dumpbin', '-verifyrootsignature',
                            str(args.output.parent / signature), str(binary)], check=True)
        if not reused:
            cache.remember(binary, command, dependency_file, started)
        return symbol, binary

    # Compute verification reads the freshly compiled root signatures.
    signatures = [p for p in programs if p[1].endswith('RootSignature.hlsl')]
    shaders = [p for p in programs if not p[1].endswith('RootSignature.hlsl')]
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        binaries = list(pool.map(compile_one, signatures))
        binaries.extend(pool.map(compile_one, shaders))
    embed(args.output, args.machine, binaries)


if __name__ == '__main__':
    main()
