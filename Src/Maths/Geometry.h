#pragma once

#include "Vector3.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace Arvo::Maths
{
	struct Ray
	{
		Vector3 Origin = Vector3::Zero();
		Vector3 Direction = Vector3::UnitZ();

		Ray() = default;
		Ray(const Vector3& origin, const Vector3& direction, bool normalizeDirection = true)
			: Origin(origin)
			, Direction(normalizeDirection ? direction.Normalized() : direction)
		{
		}

		Vector3 PointAt(float distance) const
		{
			return Origin + Direction * distance;
		}
		bool IsFinite() const
		{
			return std::isfinite(Origin.x) && std::isfinite(Origin.y) && std::isfinite(Origin.z)
				&& std::isfinite(Direction.x) && std::isfinite(Direction.y) && std::isfinite(Direction.z);
		}
		bool TryGetDistanceRay(Ray& result, float epsilon = 1.0e-8f) const
		{
			if (!IsFinite())
			{
				return false;
			}
			const float lengthSquared = Direction.LengthSquared();
			if (!std::isfinite(lengthSquared) || lengthSquared <= epsilon * epsilon)
			{
				return false;
			}
			// Intersection distances are measured in world units regardless of the input ray scale.
			result.Origin = Origin;
			result.Direction = std::fabs(lengthSquared - 1.0f) <= 1.0e-6f
				? Direction
				: Direction / std::sqrt(lengthSquared);
			return true;
		}
		static Ray FromPoints(const Vector3& origin, const Vector3& destination)
		{
			return { origin, destination - origin, true };
		}
	};

	struct AABB
	{
		Vector3 Min;
		Vector3 Max;

		AABB()
			: Min(std::numeric_limits<float>::infinity())
			, Max(-std::numeric_limits<float>::infinity())
		{
		}
		AABB(const Vector3& minimum, const Vector3& maximum)
			: Min(minimum)
			, Max(maximum)
		{
		}

		bool IsValid() const
		{
			return Min.x <= Max.x && Min.y <= Max.y && Min.z <= Max.z;
		}
		Vector3 Center() const
		{
			return IsValid() ? (Min + Max) * 0.5f : Vector3::Zero();
		}
		Vector3 Extents() const
		{
			return IsValid() ? (Max - Min) * 0.5f : Vector3::Zero();
		}
		float SurfaceArea() const
		{
			if (!IsValid())
			{
				return 0.0f;
			}
			const Vector3 size = Max - Min;
			return 2.0f * (size.x * size.y + size.y * size.z + size.z * size.x);
		}
		int LongestAxis() const
		{
			return (Max - Min).LargestAxis();
		}
		void Expand(const Vector3& point)
		{
			Min = Vector3::Min(Min, point);
			Max = Vector3::Max(Max, point);
		}
		void Expand(const AABB& bounds)
		{
			if (!bounds.IsValid())
			{
				return;
			}
			Expand(bounds.Min);
			Expand(bounds.Max);
		}
		bool Contains(const Vector3& point) const
		{
			return IsValid() && point.x >= Min.x && point.y >= Min.y && point.z >= Min.z
				&& point.x <= Max.x && point.y <= Max.y && point.z <= Max.z;
		}
		bool Intersects(const AABB& other) const
		{
			return IsValid() && other.IsValid()
				&& Min.x <= other.Max.x && Max.x >= other.Min.x
				&& Min.y <= other.Max.y && Max.y >= other.Min.y
				&& Min.z <= other.Max.z && Max.z >= other.Min.z;
		}
		bool IntersectNormalizedRay(const Ray& distanceRay, float& enterDistance, float& exitDistance,
			float maximumDistance = std::numeric_limits<float>::infinity()) const
		{
			if (!IsValid())
			{
				return false;
			}
			float enter = 0.0f;
			float exit = maximumDistance;
			for (std::size_t axis = 0; axis < 3; ++axis)
			{
				const float direction = distanceRay.Direction[axis];
				if (std::fabs(direction) <= 1.0e-8f)
				{
					if (distanceRay.Origin[axis] < Min[axis] || distanceRay.Origin[axis] > Max[axis])
					{
						return false;
					}
					continue;
				}
				const float inverseDirection = 1.0f / direction;
				float nearDistance = (Min[axis] - distanceRay.Origin[axis]) * inverseDirection;
				float farDistance = (Max[axis] - distanceRay.Origin[axis]) * inverseDirection;
				if (nearDistance > farDistance)
				{
					std::swap(nearDistance, farDistance);
				}
				enter = std::max(enter, nearDistance);
				exit = std::min(exit, farDistance);
				if (enter > exit)
				{
					return false;
				}
			}
			enterDistance = enter;
			exitDistance = exit;
			return exit >= 0.0f;
		}
		bool IntersectRay(const Ray& ray, float& enterDistance, float& exitDistance,
			float maximumDistance = std::numeric_limits<float>::infinity()) const
		{
			Ray distanceRay;
			if (!IsValid() || std::isnan(maximumDistance) || maximumDistance < 0.0f
				|| !ray.TryGetDistanceRay(distanceRay))
			{
				return false;
			}
			return IntersectNormalizedRay(distanceRay, enterDistance, exitDistance, maximumDistance);
		}

		static AABB FromTriangle(const Vector3& a, const Vector3& b, const Vector3& c)
		{
			AABB result;
			result.Expand(a);
			result.Expand(b);
			result.Expand(c);
			return result;
		}
		static AABB Empty()
		{
			return {};
		}
	};

	struct RayTriangleHit
	{
		float Distance = std::numeric_limits<float>::infinity();
		Vector3 Position = Vector3::Zero();
		Vector3 Normal = Vector3::Zero();
		Vector3 Barycentric = Vector3::Zero();
		bool FrontFace = true;
	};

	inline bool IntersectNormalizedRayTriangle(const Ray& distanceRay, const Vector3& a, const Vector3& b,
		const Vector3& c, RayTriangleHit& hit, bool cullBackFaces = false, float minimumDistance = 1.0e-6f,
		float maximumDistance = std::numeric_limits<float>::infinity())
	{
		const Vector3 edgeAB = b - a;
		const Vector3 edgeAC = c - a;
		const float edgeABLengthSquared = edgeAB.LengthSquared();
		const float edgeACLengthSquared = edgeAC.LengthSquared();
		const Vector3 geometricNormal = edgeAB.Cross(edgeAC);
		const float normalLengthSquared = geometricNormal.LengthSquared();
		if (!std::isfinite(edgeABLengthSquared) || !std::isfinite(edgeACLengthSquared)
			|| !std::isfinite(normalLengthSquared))
		{
			return false;
		}
		const double edgeProductSquared = static_cast<double>(edgeABLengthSquared) * static_cast<double>(edgeACLengthSquared);
		if (!std::isfinite(edgeProductSquared) || edgeProductSquared <= 0.0
			|| static_cast<double>(normalLengthSquared) <= 1.0e-16 * edgeProductSquared)
		{
			return false;
		}
		// Scale-relative determinant epsilon prevents rejecting tiny valid triangles whose area is below 1e-8.
		const float determinantEpsilon = static_cast<float>(1.0e-8 * std::sqrt(edgeProductSquared));
		const Vector3 determinantVector = distanceRay.Direction.Cross(edgeAC);
		const float determinant = edgeAB.Dot(determinantVector);
		if (!std::isfinite(determinant)
			|| (cullBackFaces && determinant <= determinantEpsilon)
			|| (!cullBackFaces && std::fabs(determinant) <= determinantEpsilon))
		{
			return false;
		}

		const float inverseDeterminant = 1.0f / determinant;
		const Vector3 originOffset = distanceRay.Origin - a;
		const float barycentricB = originOffset.Dot(determinantVector) * inverseDeterminant;
		if (!std::isfinite(barycentricB) || barycentricB < 0.0f || barycentricB > 1.0f)
		{
			return false;
		}
		const Vector3 cross = originOffset.Cross(edgeAB);
		const float barycentricC = distanceRay.Direction.Dot(cross) * inverseDeterminant;
		if (!std::isfinite(barycentricC) || barycentricC < 0.0f || barycentricB + barycentricC > 1.0f)
		{
			return false;
		}
		const float distance = edgeAC.Dot(cross) * inverseDeterminant;
		if (!std::isfinite(distance) || distance < minimumDistance || distance > maximumDistance)
		{
			return false;
		}

		hit.Distance = distance;
		hit.Position = distanceRay.PointAt(distance);
		hit.Normal = geometricNormal.Normalized();
		hit.Barycentric = { 1.0f - barycentricB - barycentricC, barycentricB, barycentricC };
		hit.FrontFace = determinant > 0.0f;
		return true;
	}

	inline bool IntersectRayTriangle(const Ray& ray, const Vector3& a, const Vector3& b, const Vector3& c,
		RayTriangleHit& hit, bool cullBackFaces = false, float minimumDistance = 1.0e-6f,
		float maximumDistance = std::numeric_limits<float>::infinity())
	{
		Ray distanceRay;
		if (!std::isfinite(minimumDistance) || minimumDistance < 0.0f
			|| std::isnan(maximumDistance) || maximumDistance < minimumDistance
			|| !ray.TryGetDistanceRay(distanceRay))
		{
			return false;
		}
		return IntersectNormalizedRayTriangle(distanceRay, a, b, c, hit, cullBackFaces,
			minimumDistance, maximumDistance);
	}
}
