//! Transcendental functions computed by the pure-Rust `libm` crate instead
//! of the platform's C math library. The platform implementations differ by
//! ULPs between glibc, macOS and MSVC, and in 3D rendering such a difference
//! in a camera angle or a shading term can flip a depth-sort tie or a
//! rounded coordinate, so the same scene would draw differently per
//! platform. Every method gives the same bits on every target.

pub(crate) trait PortableMath {
  fn p_sin(self) -> f64;
  fn p_cos(self) -> f64;
  fn p_tan(self) -> f64;
  fn p_sin_cos(self) -> (f64, f64);
  fn p_asin(self) -> f64;
  fn p_acos(self) -> f64;
  fn p_atan2(self, x: f64) -> f64;
  fn p_hypot(self, other: f64) -> f64;
  fn p_cbrt(self) -> f64;
  fn p_powf(self, e: f64) -> f64;
}

impl PortableMath for f64 {
  fn p_sin(self) -> f64 {
    libm::sin(self)
  }
  fn p_cos(self) -> f64 {
    libm::cos(self)
  }
  fn p_tan(self) -> f64 {
    libm::tan(self)
  }
  fn p_sin_cos(self) -> (f64, f64) {
    libm::sincos(self)
  }
  fn p_asin(self) -> f64 {
    libm::asin(self)
  }
  fn p_acos(self) -> f64 {
    libm::acos(self)
  }
  fn p_atan2(self, x: f64) -> f64 {
    libm::atan2(self, x)
  }
  fn p_hypot(self, other: f64) -> f64 {
    libm::hypot(self, other)
  }
  fn p_cbrt(self) -> f64 {
    libm::cbrt(self)
  }
  fn p_powf(self, e: f64) -> f64 {
    libm::pow(self, e)
  }
}

#[cfg(test)]
mod tests {
  use super::PortableMath;

  #[test]
  fn matches_the_exact_values() {
    assert_eq!(0.0f64.p_sin_cos(), (0.0, 1.0));
    assert_eq!(1.0f64.p_atan2(0.0), std::f64::consts::FRAC_PI_2);
    assert_eq!(3.0f64.p_hypot(4.0), 5.0);
    assert_eq!(27.0f64.p_cbrt(), 3.0);
    assert_eq!(2.0f64.p_powf(10.0), 1024.0);
  }
}
