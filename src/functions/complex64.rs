//! A machine complex number with the usual operators, for the numeric
//! solvers that work in the complex plane.

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Complex64 {
  pub re: f64,
  pub im: f64,
}

impl Complex64 {
  pub(crate) const ZERO: Self = Self::new(0.0, 0.0);
  pub(crate) const ONE: Self = Self::new(1.0, 0.0);

  pub(crate) const fn new(re: f64, im: f64) -> Self {
    Self { re, im }
  }

  pub(crate) fn abs(self) -> f64 {
    self.re.hypot(self.im)
  }

  pub(crate) fn scale(self, factor: f64) -> Self {
    Self::new(self.re * factor, self.im * factor)
  }

  pub(crate) fn is_finite(self) -> bool {
    self.re.is_finite() && self.im.is_finite()
  }
}

impl Add for Complex64 {
  type Output = Self;
  fn add(self, o: Self) -> Self {
    Self::new(self.re + o.re, self.im + o.im)
  }
}

impl Sub for Complex64 {
  type Output = Self;
  fn sub(self, o: Self) -> Self {
    Self::new(self.re - o.re, self.im - o.im)
  }
}

impl Mul for Complex64 {
  type Output = Self;
  fn mul(self, o: Self) -> Self {
    Self::new(
      self.re * o.re - self.im * o.im,
      self.re * o.im + self.im * o.re,
    )
  }
}

impl Div for Complex64 {
  type Output = Self;
  fn div(self, o: Self) -> Self {
    // Smith's method: no overflow in the squared modulus.
    if o.re.abs() >= o.im.abs() {
      let r = o.im / o.re;
      let d = o.re + o.im * r;
      Self::new((self.re + self.im * r) / d, (self.im - self.re * r) / d)
    } else {
      let r = o.re / o.im;
      let d = o.re * r + o.im;
      Self::new((self.re * r + self.im) / d, (self.im * r - self.re) / d)
    }
  }
}

impl Neg for Complex64 {
  type Output = Self;
  fn neg(self) -> Self {
    Self::new(-self.re, -self.im)
  }
}

impl AddAssign for Complex64 {
  fn add_assign(&mut self, o: Self) {
    *self = *self + o;
  }
}

impl SubAssign for Complex64 {
  fn sub_assign(&mut self, o: Self) {
    *self = *self - o;
  }
}
