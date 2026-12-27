// Small stand-ins for the parts of Boost and, on Windows, of POSIX that KITTI's evaluate_object.cpp uses.
// Only four corner points and their overlap are needed. Tested on Windows with Visual Studio 2019, not yet on Linux.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#ifdef _WIN32
#define strcasecmp _stricmp
#define popen _popen
#define pclose _pclose
#endif

#define BOOST_GEOMETRY_REGISTER_C_ARRAY_CS(x)

namespace boost {
namespace numeric { namespace ublas {

template <typename T> struct matrix {
  int rows, cols;
  std::vector<T> values;
  matrix(int r, int c) : rows(r), cols(c), values(r * c) {}
  T& operator()(int r, int c) { return values[r * cols + c]; }
  T operator()(int r, int c) const { return values[r * cols + c]; }
  std::vector<T>& data() { return values; }
};

template <typename T> matrix<T> prod(const matrix<T>& a, const matrix<T>& b) {
  matrix<T> out(a.rows, b.cols);
  for (int i = 0; i < a.rows; i++)
    for (int j = 0; j < b.cols; j++)
      for (int k = 0; k < a.cols; k++) out(i, j) += a(i, k) * b(k, j);
  return out;
}

}}  // namespace numeric::ublas

namespace geometry {
namespace model {
namespace d2 { template <typename T> struct point_xy { T x, y; }; }
template <typename P> struct polygon {
  std::vector<P> corners;   // without the repeated last point
  double fixed_area = -1;   // used for the union, of which only the area is needed
};
}  // namespace model

template <typename Poly> double area(const Poly& p) {
  if (p.fixed_area >= 0) return p.fixed_area;
  double sum = 0;
  for (size_t i = 0; i < p.corners.size(); i++) {
    const auto &a = p.corners[i], &b = p.corners[(i + 1) % p.corners.size()];
    sum += a.x * b.y - b.x * a.y;
  }
  return std::fabs(sum) / 2;
}

template <typename Poly> void append(Poly& p, const double (&points)[5][2]) {
  for (int i = 0; i < 4; i++) p.corners.push_back({points[i][0], points[i][1]});
}

// Overlap of two convex polygons: cut a along every edge of b (Sutherland-Hodgman).
template <typename Poly> void intersection(const Poly& a, const Poly& b, std::vector<Poly>& out) {
  Poly rest = a;
  double turn = 0;
  for (size_t i = 0; i < b.corners.size(); i++) {
    const auto &p = b.corners[i], &q = b.corners[(i + 1) % b.corners.size()];
    turn += p.x * q.y - q.x * p.y;
  }
  const double sign = turn >= 0 ? 1 : -1;
  for (size_t i = 0; i < b.corners.size() && !rest.corners.empty(); i++) {
    const auto p = b.corners[i], q = b.corners[(i + 1) % b.corners.size()];
    auto side = [&](const auto& c) { return sign * ((q.x - p.x) * (c.y - p.y) - (q.y - p.y) * (c.x - p.x)); };
    Poly next;
    for (size_t k = 0; k < rest.corners.size(); k++) {
      const auto c = rest.corners[k], d = rest.corners[(k + 1) % rest.corners.size()];
      const double sc = side(c), sd = side(d);
      if (sc >= 0) next.corners.push_back(c);
      if ((sc > 0 && sd < 0) || (sc < 0 && sd > 0)) {
        const double t = sc / (sc - sd);
        next.corners.push_back({c.x + t * (d.x - c.x), c.y + t * (d.y - c.y)});
      }
    }
    rest = next;
  }
  if (rest.corners.size() >= 3) out.push_back(rest);
}

template <typename Poly> void union_(const Poly& a, const Poly& b, std::vector<Poly>& out) {
  std::vector<Poly> both;
  intersection(a, b, both);
  Poly joined;
  joined.fixed_area = area(a) + area(b) - (both.empty() ? 0 : area(both.front()));
  out.push_back(joined);
}
}  // namespace geometry
}  // namespace boost
