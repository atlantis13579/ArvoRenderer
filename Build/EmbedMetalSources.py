"""Embed native MSL compilation units with #line directives, resolving local includes safely."""
import argparse
from pathlib import Path
import re


def is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def compilation_unit(path: Path, root: Path, active=()):
    path = path.resolve()
    root_resolved = root.resolve()
    if not is_within(path, root_resolved) or path in active:
        raise ValueError('Metal include must be local and acyclic: ' + str(path))
    relative = path.relative_to(root_resolved).as_posix()
    lines = path.read_text(encoding='utf-8').splitlines()
    once_pattern = re.compile(r'^[ \t]*#pragma[ \t]+once[ \t]*$')
    include_pattern = re.compile(r'^[ \t]*#include[ \t]+"([^"]+)"[ \t]*(?://.*)?$')
    has_once = any(once_pattern.match(line) for line in lines)
    guard = 'ARVO_EMBED_ONCE_' + re.sub(r'[^a-zA-Z0-9]', '_', relative)

    output = []
    if has_once:
        output.append(f'#ifndef {guard}')
        output.append(f'#define {guard}')
    output.append(f'#line 1 "{relative}"')

    in_block_comment = False
    for line_no, line in enumerate(lines, start=1):
        stripped = line
        if in_block_comment:
            end_idx = stripped.find('*/')
            if end_idx < 0:
                output.append(line)
                continue
            in_block_comment = False
            stripped = stripped[end_idx + 2:]
        while '/*' in stripped:
            start_idx = stripped.find('/*')
            end_idx = stripped.find('*/', start_idx + 2)
            if end_idx < 0:
                in_block_comment = True
                stripped = stripped[:start_idx]
                break
            stripped = stripped[:start_idx] + ' ' + stripped[end_idx + 2:]

        if once_pattern.match(stripped):
            output.append('')
            continue

        match = include_pattern.match(stripped)
        if match is not None:
            dependency = path.parent / match.group(1)
            output.append(compilation_unit(dependency, root_resolved, (*active, path)))
            output.append(f'#line {line_no + 1} "{relative}"')
            continue

        output.append(line)

    if has_once:
        output.append('#endif')
    return '\n'.join(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    folder = args.root / 'Src/RayTracer/Backends/Metal'
    programs = (
        ('MetalMicropolygonSource', 'MicropolygonDicing.metal'),
        ('MetalSpectralPrepareSource', 'SpectralPrepare.metal'),
        ('MetalWhittedSource', 'Whitted.metal'),
        ('MetalPathTracingSource', 'PathTracing.metal'),
        ('MetalDistributedRaySource', 'DistributedRayTracing.metal'),
        ('MetalBidirectionalSource', 'BidirectionalPathTracing.metal'),
        ('MetalMetropolisSource', 'MetropolisLightTransport.metal'),
        ('MetalPhotonSource', 'PhotonMapping.metal'),
        ('MetalPpmSource', 'ProgressivePhotonMapping.metal'),
        ('MetalPointGiSource', 'PointBasedGlobalIllumination.metal'),
        ('MetalSpatialDenoiseSource', 'SpatialDenoise.metal'),
        ('MetalAdaptiveDenoiseSource', 'AdaptiveDenoise.metal'),
        ('MetalGeometryGuidesSource', 'GeometryGuides.metal'),
        ('MetalTemporalDenoiseSource', 'TemporalDenoise.metal'),
        ('MetalFilmSource', 'Film.metal'),
        ('MetalVcmSource', 'VertexConnectionMerging.metal'),
    )
    delimiter = 'ARVO_METAL'
    header = ['#pragma once', '// Native MSL with local includes expanded; no algorithm translation.',
              'namespace Arvo::RayTracing::Detail', '{']
    for symbol, filename in programs:
        source = compilation_unit(folder / filename, folder)
        if f'){delimiter}"' in source:
            raise ValueError('MSL contains the embedding delimiter')
        header.append(f'inline constexpr const char {symbol}[] = R"{delimiter}({source}){delimiter}";')
    header.append('}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text('\n'.join(header) + '\n', encoding='utf-8')
    temporary.replace(args.output)


if __name__ == '__main__':
    main()
