use super::*;

fn svg(expr: &str) -> String {
  clear_state();
  interpret(&format!("ExportString[{expr}, \"SVG\"]")).unwrap()
}

/// How many filled `<polygon>` elements an SVG draws.
fn polygon_count(svg: &str) -> usize {
  svg.matches("<polygon").count()
}

/// The distinct `fill="rgb(…)"` colors an SVG uses.
fn fills(svg: &str) -> std::collections::BTreeSet<String> {
  svg
    .split("fill=\"rgb(")
    .skip(1)
    .filter_map(|s| s.split(')').next().map(str::to_string))
    .collect()
}

mod solids {
  use super::*;

  /// A surface lying on a `Cylinder`'s side (a band of quads inscribed in
  /// the same circle) stays behind it: Wolfram draws the cylinder as its
  /// exact round surface, which lies outside every inscribed polygon.
  /// Regression: the cylinder was tessellated as an inscribed 48-gon, so a
  /// finer band on it (an Oldham coupling's rings around a disk) lay
  /// outside it and hid it.
  #[test]
  fn a_band_inscribed_in_a_cylinder_stays_behind_it() {
    let s = svg(
      "Graphics3D[{Red, Cylinder[{{0, 0, 0}, {0, 0, 1}}, 1], Blue, \
       Polygon[Table[{{Cos[t], Sin[t], 0.2}, \
       {Cos[t + Pi/60], Sin[t + Pi/60], 0.2}, \
       {Cos[t + Pi/60], Sin[t + Pi/60], 0.8}, {Cos[t], Sin[t], 0.8}}, \
       {t, Pi, 2 Pi - Pi/60, Pi/60}]]}, \
       Lighting -> {{\"Ambient\", White}}, ViewPoint -> {0, -10, 1}, \
       Boxed -> False]",
    );
    // Each polygon's corners on the page and its fill, in drawing order.
    let polys: Vec<(Vec<(f64, f64)>, &str)> = s
      .split("<polygon points=\"")
      .skip(1)
      .map(|p| {
        let pts = p
          .split('"')
          .next()
          .unwrap()
          .split_whitespace()
          .map(|xy| {
            let (x, y) = xy.split_once(',').unwrap();
            (x.parse().unwrap(), y.parse().unwrap())
          })
          .collect();
        let fill = p.split("fill=\"").nth(1).unwrap().split('"').next();
        (pts, fill.unwrap())
      })
      .collect();
    let inside = |(x, y): (f64, f64), poly: &[(f64, f64)]| {
      let mut odd = false;
      for k in 0..poly.len() {
        let ((x1, y1), (x2, y2)) =
          (poly[k], poly[(k + poly.len() - 1) % poly.len()]);
        if (y1 > y) != (y2 > y) && x < (x2 - x1) * (y - y1) / (y2 - y1) + x1 {
          odd = !odd;
        }
      }
      odd
    };
    let mut blue = 0;
    for (i, (pts, fill)) in polys.iter().enumerate() {
      if *fill != "rgb(0,0,255)" {
        continue;
      }
      blue += 1;
      let n = pts.len() as f64;
      let center = (
        pts.iter().map(|p| p.0).sum::<f64>() / n,
        pts.iter().map(|p| p.1).sum::<f64>() / n,
      );
      assert!(
        polys[i + 1..]
          .iter()
          .any(|(q, f)| *f == "rgb(255,0,0)" && inside(center, q)),
        "band face {i} at {center:?} is drawn over the cylinder"
      );
    }
    assert!(blue > 20, "{blue} band faces");
  }

  /// Round solids stacked exactly on one another are drawn once: the one
  /// given last hides the others. Regression: every copy was tessellated,
  /// and the facets of the copies underneath were painted over the rim
  /// outline of the one on top, breaking it into dashes.
  #[test]
  fn coinciding_round_solids_are_drawn_once() {
    let scene = |prims: &str| {
      svg(&format!(
        "Graphics3D[{{{prims}}}, PlotRange -> 2, Boxed -> False]"
      ))
    };
    for solid in [
      "Cylinder[{{0, 0, 0}, {0.3, 0.2, 1}}, 0.4]",
      "Sphere[{0.2, 0.1, 0.3}, 0.7]",
    ] {
      let once = scene(solid);
      assert_eq!(
        scene(&format!("{solid}, {solid}, {solid}")),
        once,
        "{solid}"
      );
      // A copy moved onto the same place by a transformation counts too.
      assert_eq!(
        scene(&format!(
          "Translate[Translate[{solid}, {{1, 2, 3}}], {{-1, -2, -3}}], {solid}"
        )),
        once,
        "{solid}"
      );
      // The last one given is the one seen.
      assert_eq!(
        scene(&format!("{{Red, {solid}}}, {{Blue, {solid}}}")),
        scene(&format!("{{Blue, {solid}}}")),
        "{solid}"
      );
      // A see-through copy on top hides nothing.
      assert!(
        polygon_count(&scene(&format!("{solid}, {{Opacity[0.5], {solid}}}")))
          > polygon_count(&once),
        "{solid}"
      );
    }
    // A cylinder given from its other end is the same solid.
    assert_eq!(
      polygon_count(&scene(
        "Cylinder[{{0, 0, 0}, {0, 0, 1}}, 0.4], \
         Cylinder[{{0, 0, 1}, {0, 0, 0}}, 0.4]"
      )),
      polygon_count(&scene("Cylinder[{{0, 0, 0}, {0, 0, 1}}, 0.4]"))
    );
    // Solids of another size or place are all kept.
    assert!(
      polygon_count(&scene(
        "Cylinder[{{0, 0, 0}, {0, 0, 1}}, 0.4], \
         Cylinder[{{0, 0, 0}, {0, 0, 1}}, 0.3], \
         Cylinder[{{0, 0, 0}, {0, 0, 1.2}}, 0.4]"
      )) > 2 * polygon_count(&scene("Cylinder[{{0, 0, 0}, {0, 0, 1}}, 0.4]"))
    );
  }

  /// The end disks two opaque cylinders press against each other are not
  /// drawn: a rod cut in two touching halves draws as the whole rod.
  /// Regression: an orbital lobe drawn as a stack of ~80 thin disks kept
  /// every pair of touching ends, invisible facets that made each picture
  /// take seconds to sort.
  #[test]
  fn touching_cylinder_ends_are_not_drawn() {
    let scene = |prims: &str| {
      svg(&format!(
        "Graphics3D[{{EdgeForm[], {prims}}}, Boxed -> False, \
         ViewPoint -> {{1.3, -2.4, -2}}]"
      ))
    };
    let whole = polygon_count(&scene("Cylinder[{{0, 0, 0}, {0, 0, 2}}, 0.4]"));
    assert_eq!(
      polygon_count(&scene(
        "Cylinder[{{0, 0, 0}, {0, 0, 1}}, 0.4], \
         Cylinder[{{0, 0, 1}, {0, 0, 2}}, 0.4]"
      )),
      whole
    );
    // Apart, the ends facing each other are drawn.
    assert!(
      polygon_count(&scene(
        "Cylinder[{{0, 0, 0}, {0, 0, 1}}, 0.4], \
         Cylinder[{{0, 0, 1.001}, {0, 0, 2}}, 0.4]"
      )) > whole
    );
  }

  /// Of several translucent faces lying exactly on one another, only the
  /// last one drawn is seen, as in Wolfram's depth peeling: a wall shared by
  /// two translucent cells is not a blend of both cells' colors. The part
  /// of a face that sticks out from under the later one keeps its color.
  /// Regression: every coincident face was composited, so the shared walls
  /// came out too dark and tinted by the hidden color.
  #[test]
  fn coincident_translucent_faces_show_the_last_one_only() {
    let square = "Polygon[{{0, 0, 0}, {2, 0, 0}, {2, 2, 0}, {0, 2, 0}}]";
    // The same square listed from another corner, so it is triangulated
    // along the other diagonal.
    let turned = "Polygon[{{2, 0, 0}, {2, 2, 0}, {0, 2, 0}, {0, 0, 0}}]";
    // Covers only the right half.
    let half = "Polygon[{{1, 0, 0}, {2, 0, 0}, {2, 2, 0}, {1, 2, 0}}]";
    let red = "Glow[Red], Black";
    let blue = "Glow[Blue], Black";
    let scene = |prims: &str| {
      svg(&format!(
        "Graphics3D[{{{prims}}}, PlotRange -> 3, Boxed -> False, \
         Lighting -> None]"
      ))
    };
    // Screen area filled in each color, by the shoelace formula.
    let area = |s: &str, color: &str| -> f64 {
      s.lines()
        .filter(|l| l.contains(&format!("fill=\"{color}\"")))
        .filter_map(|l| {
          l.split_once("points=\"").or_else(|| l.split_once(" d=\""))
        })
        .flat_map(|(_, rest)| rest.split('"').next().unwrap().split('Z'))
        .map(|ring| {
          let p: Vec<(f64, f64)> = ring
            .split_whitespace()
            .filter_map(|t| {
              let (x, y) = t.trim_start_matches(['M', 'L']).split_once(',')?;
              Some((x.parse().ok()?, y.parse().ok()?))
            })
            .collect();
          (0..p.len())
            .map(|k| {
              let (a, b) = (p[k], p[(k + 1) % p.len()]);
              a.0 * b.1 - b.0 * a.1
            })
            .sum::<f64>()
            .abs()
            / 2.0
        })
        .sum()
    };
    let (r, b) = ("rgb(255,0,0)", "rgb(0,0,255)");
    let whole = area(&scene(&format!("{red}, Opacity[0.5], {square}")), r);
    assert!(whole > 100.0, "{whole}");
    // The pieces of an opaque face reach half a pixel over each other.
    let near = |got: f64, want: f64| (got - want).abs() < 0.05 * whole;

    // `Opacity[1]` takes part in the translucent pass like any other.
    for (first, second) in [("0.5", "0.3"), ("1", "0.3"), ("0.3", "1")] {
      for top in [square, turned] {
        let s = scene(&format!(
          "{{Opacity[{first}], {red}, {square}}}, \
           {{Opacity[{second}], {blue}, {top}}}"
        ));
        assert!(area(&s, r) == 0.0, "{first} {second} {top}: {s}");
        assert!(near(area(&s, b), whole), "{first} {second} {top}: {s}");
      }
    }

    // A face covered in part is cut, without outlining the cut.
    let s = scene(&format!(
      "{{Opacity[0.5], {red}, {square}}}, {{Opacity[0.5], {blue}, {half}}}"
    ));
    let covered = area(&s, b);
    assert!(covered > 0.2 * whole, "{s}");
    assert!(near(area(&s, r) + covered, whole), "{s}");

    // A plainly opaque face is drawn before the translucent ones and stays.
    let s = scene(&format!(
      "{{{red}, {square}}}, {{Opacity[0.5], {blue}, {square}}}"
    ));
    assert!(near(area(&s, r), whole), "{s}");

    // Faces in different planes are all kept.
    let s = scene(&format!(
      "{{Opacity[0.5], {red}, {square}}}, \
       {{Opacity[0.5], {blue}, Translate[{square}, {{0, 0, 1}}]}}"
    ));
    assert!(near(area(&s, r), whole), "{s}");
    assert!(area(&s, b) > 0.5 * whole, "{s}");
  }

  /// Lines and dots inside a see-through sphere are painted between its
  /// far and near halves without cutting either half into many separately
  /// composited layers. Regression: every run of line pieces closed the
  /// open translucent layers, so the far half came out as dozens of
  /// groups whose shared cuts showed as light seams across the ball.
  #[test]
  fn lines_inside_a_translucent_sphere_keep_its_halves_whole() {
    let s = svg(
      "Graphics3D[{Opacity[0.5], Sphere[], Opacity[1], \
       Line[{{-1, 0, 0}, {1, 0, 0}}], Line[{{0, -1, 0}, {0, 1, 0}}], \
       Point[{0, 0, 0}]}, Boxed -> False, ImageSize -> 300]",
    );
    let groups = s.matches("<g opacity=\"0.5\">").count();
    assert!(
      (2..15).contains(&groups),
      "expected the halves in a few layers, got {groups}"
    );
    // The largest layer holds most of the far half.
    let largest = s
      .split("<g opacity=\"0.5\">")
      .skip(1)
      .map(|g| g.split("</g>").next().unwrap().matches("<polygon").count())
      .max()
      .unwrap();
    assert!(largest > polygon_count(&s) / 3, "largest layer: {largest}");
    // The lines and the dot are still drawn, after the first layer.
    let after_far = s.split_once("</g>").unwrap().1;
    assert!(
      after_far.contains("<polyline") || after_far.contains("<line"),
      "{s}"
    );
    assert!(after_far.contains("<circle"), "{s}");
  }

  /// A see-through sheet that nowhere passes in front of itself is painted
  /// as one layer however finely it is sampled. Regression: the open
  /// translucent layers were closed after every 4096 facets, which cut a
  /// finely sampled surface along ragged rings of facets whose shared,
  /// anti-aliased edges showed as dark seams.
  #[test]
  fn finely_sampled_translucent_sheet_is_one_layer() {
    let s = svg(
      "ContourPlot3D[z == x y/4, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, \
       ContourStyle -> Directive[Green, Opacity[0.7]], PlotPoints -> 45, \
       Mesh -> None, BoundaryStyle -> None, Axes -> False, Boxed -> False]",
    );
    let polygons = polygon_count(&s);
    assert!(polygons > 5000, "only {polygons} facets");
    assert_eq!(s.matches("<g opacity=").count(), 1);
  }

  /// Facets too wide for the screen index of a translucent layer are still
  /// kept apart from the ones they overlap: two coarsely sampled see-through
  /// sheets, one behind the other, take a layer each.
  #[test]
  fn overlapping_wide_translucent_facets_take_separate_layers() {
    let s = svg(
      "ContourPlot3D[{z == -0.6, z == 0.1 + x/9}, {x, -1, 1}, {y, -1, 1}, \
       {z, -1, 1}, ContourStyle -> Opacity[0.5], PlotPoints -> 3, \
       Mesh -> None, BoundaryStyle -> None, Axes -> False, \
       Boxed -> False, ImageSize -> 800]",
    );
    let polygons = polygon_count(&s);
    assert!(polygons < 100, "{polygons} facets are not wide");
    assert_eq!(s.matches("<g opacity=").count(), 2, "{s}");
  }

  /// Points marked on and just above a see-through sphere leave its near
  /// half in one layer: only the few facets that lie over a dot follow it.
  /// Regression: a dot crossing the open translucent layers closed them,
  /// so the near half was split into two layers along a jagged ring whose
  /// shared cuts showed as seams across the ball.
  #[test]
  fn points_on_a_translucent_sphere_keep_its_near_half_whole() {
    let s = svg(
      "Graphics3D[{Opacity[0.5], Sphere[], PointSize[Large], Opacity[1], \
       Red, Point[{0, 0, 1.1}], Yellow, Point[{0, 0, 1}]}, \
       Boxed -> False, ImageSize -> 300]",
    );
    let mut layers: Vec<usize> = s
      .split("<g opacity=\"0.5\">")
      .skip(1)
      .map(|g| g.split("</g>").next().unwrap().matches("<polygon").count())
      .collect();
    let total: usize = layers.iter().sum();
    layers.sort_unstable_by(|a, b| b.cmp(a));
    let rest = total - layers.iter().take(2).sum::<usize>();
    assert!(rest <= 12, "layers {layers:?}");
    assert!(layers[1] > total / 3, "layers {layers:?}");
    // Both dots are drawn, after the far half.
    let after_far = s.split_once("</g>").unwrap().1;
    assert_eq!(after_far.matches("<circle").count(), 2, "{s}");
  }

  /// The far half of a see-through sphere is lit on its inner side right
  /// out to the outline, as its neighboring band is. Regression: under a
  /// perspective view (here a `PlotRange` larger than the sphere moves the
  /// eye away), the far half's outermost band came within the facets'
  /// spread of facing the eye and was lit on its outer side — a dark,
  /// differently colored ring around the sphere.
  #[test]
  fn translucent_sphere_far_rim_matches_its_neighbor_band() {
    let s = svg(
      "Graphics3D[{Opacity[0.4], Sphere[]}, Boxed -> False, \
       PlotRange -> 1.3, ImageSize -> 450]",
    );
    let mut paints: std::collections::HashMap<&str, [f64; 3]> =
      std::collections::HashMap::new();
    for def in s.split("<linearGradient id=\"").skip(1) {
      let id = def.split('"').next().unwrap();
      let def = def.split("</linearGradient>").next().unwrap();
      let stops: Vec<[f64; 3]> = def
        .split("stop-color=\"#")
        .skip(1)
        .map(|c| {
          [0, 2, 4]
            .map(|k| u8::from_str_radix(&c[k..k + 2], 16).unwrap() as f64)
        })
        .collect();
      let n = stops.len() as f64;
      paints.insert(
        id,
        [0, 1, 2].map(|k| stops.iter().map(|c| c[k]).sum::<f64>() / n),
      );
    }
    // The far half is the first of the two translucent layers.
    let far = s.split("<g opacity=").nth(1).expect("a translucent layer");
    let far = far.split("</g>").next().unwrap();
    let facets: Vec<(Vec<(f64, f64)>, &str)> = far
      .split("<polygon points=\"")
      .skip(1)
      .map(|poly| {
        let points = poly.split('"').next().unwrap();
        let pts = points
          .split_whitespace()
          .map(|p| {
            let (x, y) = p.split_once(',').unwrap();
            (x.parse().unwrap(), y.parse().unwrap())
          })
          .collect();
        let id = poly
          .split("fill=\"url(#")
          .nth(1)
          .and_then(|f| f.split(')').next())
          .unwrap_or("");
        (pts, id)
      })
      .collect();
    let all: Vec<(f64, f64)> =
      facets.iter().flat_map(|f| f.0.iter().copied()).collect();
    let (x0, x1) = all
      .iter()
      .fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.0), b.max(p.0)));
    let (y0, y1) = all
      .iter()
      .fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.1), b.max(p.1)));
    let (cx, cy, r) = (x0.midpoint(x1), y0.midpoint(y1), (x1 - x0) / 2.0);
    let inside = |(x, y): (f64, f64), poly: &[(f64, f64)]| {
      let mut c = false;
      for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + poly.len() - 1) % poly.len()]);
        if (a.1 > y) != (b.1 > y)
          && x < (b.0 - a.0) * (y - a.1) / (b.1 - a.1) + a.0
        {
          c = !c;
        }
      }
      c
    };
    // The color of the far-half facet under a point on the left of the
    // sphere's horizontal diameter, `frac` of the radius from its center.
    let paint_at = |frac: f64| {
      let at = (cx - frac * r, cy + 0.3);
      facets
        .iter()
        .find(|(pts, id)| !id.is_empty() && inside(at, pts))
        .map_or_else(|| panic!("no facet at {at:?}"), |(_, id)| paints[id])
    };
    let (rim, band) = (paint_at(0.97), paint_at(0.88));
    assert!(
      (0..3).all(|k| (rim[k] - band[k]).abs() < 64.0),
      "rim {rim:?} vs neighboring band {band:?}"
    );
  }

  /// The facets on the silhouette of a cylinder are lit on their outer
  /// side. Under a single light from above, the underside of a lying
  /// cylinder is dark right down to its lower outline. Regression: the
  /// facets next to the outline were lit as if seen from inside, a bright
  /// saw-toothed fringe along the dark edge.
  #[test]
  fn cylinder_silhouette_facets_are_lit_from_outside() {
    let s = svg(
      "Graphics3D[{White, Cylinder[{{-2, 0, 0}, {2, 0, 0}}, 0.5]}, \
       Lighting -> {{\"Directional\", White, {{0, 0, 10}, {0, 0, 0}}}}, \
       ViewPoint -> {0, -10, 1}, Boxed -> False, ImageSize -> 400]",
    );
    // The colors a paint server blends between.
    let mut paints: std::collections::HashMap<&str, Vec<u8>> =
      std::collections::HashMap::new();
    for def in s.split("<linearGradient id=\"").skip(1) {
      let id = def.split('"').next().unwrap();
      let def = def.split("</linearGradient>").next().unwrap();
      let levels = def
        .split("stop-color=\"#")
        .skip(1)
        .map(|c| u8::from_str_radix(&c[..2], 16).unwrap())
        .collect();
      paints.insert(id, levels);
    }
    // The brightest red level of each facet, with the facet's top and
    // bottom on the page.
    let mut facets: Vec<(f64, f64, u8)> = Vec::new();
    for poly in s.split("<polygon points=\"").skip(1) {
      let points = poly.split('"').next().unwrap();
      let ys: Vec<f64> = points
        .split_whitespace()
        .map(|p| p.split(',').nth(1).unwrap().parse().unwrap())
        .collect();
      let fill = poly.split("fill=\"").nth(1).unwrap();
      let level = if let Some(id) = fill.strip_prefix("url(#") {
        let id = id.split(')').next().unwrap();
        *paints[id].iter().max().unwrap()
      } else {
        let rgb = fill.strip_prefix("rgb(").expect("a plain fill");
        rgb.split(',').next().unwrap().parse().unwrap()
      };
      facets.push((
        ys.iter().copied().fold(f64::MAX, f64::min),
        ys.iter().copied().fold(f64::MIN, f64::max),
        level,
      ));
    }
    let top = facets.iter().map(|f| f.0).fold(f64::MAX, f64::min);
    let bottom = facets.iter().map(|f| f.1).fold(f64::MIN, f64::max);
    let low = top + 0.8 * (bottom - top);
    let underside: Vec<_> = facets.iter().filter(|f| f.0 > low).collect();
    assert!(underside.len() > 10, "{} facets", underside.len());
    assert!(
      underside.iter().all(|f| f.2 < 40),
      "lit facets on the underside: {:?}",
      underside.iter().filter(|f| f.2 >= 40).collect::<Vec<_>>()
    );
    // The top of the cylinder is lit.
    assert!(facets.iter().any(|f| f.2 > 200));
  }

  /// The outline of a cylinder's end is one unbroken line however small
  /// the cylinder is drawn. Regression: at a few pixels across, the
  /// widened fills of the next facets around the rim, drawn after a rim
  /// segment, covered half of it and left the rim as a row of dots.
  #[test]
  fn rim_of_a_tiny_cylinder_is_drawn_over_the_facets_beside_it() {
    let s = svg(
      "Graphics3D[Cylinder[{{0, 0, 0}, {0, 0, 0.9}}, 0.4], \
       PlotRange -> {{-16, 16}, {-16, 16}, {-2, 20}}, Boxed -> False, \
       ImageSize -> 350]",
    );
    let elements: Vec<&str> = s.lines().collect();
    let points = |el: &str| -> Vec<(f64, f64)> {
      el.split("points=\"")
        .nth(1)
        .and_then(|p| p.split('"').next())
        .unwrap_or("")
        .split_whitespace()
        .filter_map(|p| {
          let (x, y) = p.split_once(',')?;
          Some((x.parse().ok()?, y.parse().ok()?))
        })
        .collect()
    };
    let attr = |el: &str, name: &str| -> f64 {
      el.split(&format!("{name}=\""))
        .nth(1)
        .and_then(|v| v.split('"').next())
        .and_then(|v| v.parse().ok())
        .unwrap()
    };
    let mut rims = 0;
    for (i, el) in elements.iter().enumerate() {
      if !el.starts_with("<line ") {
        continue;
      }
      rims += 1;
      let mid = (
        f64::midpoint(attr(el, "x1"), attr(el, "x2")),
        f64::midpoint(attr(el, "y1"), attr(el, "y2")),
      );
      // No facet painted later has a corner within a third of a pixel of
      // the middle of the segment.
      for later in elements[i + 1..]
        .iter()
        .filter(|e| e.starts_with("<polygon"))
      {
        assert!(
          points(later)
            .iter()
            .all(|p| (p.0 - mid.0).hypot(p.1 - mid.1) > 0.3),
          "{later} is painted over {el}"
        );
      }
    }
    assert!(rims > 20, "{rims} rim segments");
  }

  /// A large polygon hides the outlines of a solid lying just behind it,
  /// however close the two are compared with the polygon's size.
  /// Regression: a face counted as in front of a line only when it was 1%
  /// of its own size in front, so the cap outlines of a roller tucked just
  /// under a wide table top were drawn over the top as stray arcs.
  #[test]
  fn large_polygon_hides_the_outline_of_a_solid_just_behind_it() {
    let s = svg(
      "Graphics3D[{Cylinder[{{0.7, 0.3, 0.7}, {0.7, 0.4, 0.7}}, 0.04], \
       Blue, Polygon[{{0, -0.1, 0.743}, {1, -0.1, 0.743}, \
       {1, 0.5, 0.743}, {0, 0.5, 0.743}}]}, ViewPoint -> {3, -4, 1}, \
       Boxed -> False, Lighting -> {{\"Ambient\", White}}]",
    );
    let points = |el: &str| -> Vec<(f64, f64)> {
      el.split("points=\"")
        .nth(1)
        .and_then(|p| p.split('"').next())
        .unwrap_or("")
        .split_whitespace()
        .filter_map(|p| {
          let (x, y) = p.split_once(',')?;
          Some((x.parse().ok()?, y.parse().ok()?))
        })
        .collect()
    };
    let attr = |el: &str, name: &str| -> f64 {
      el.split(&format!("{name}=\""))
        .nth(1)
        .and_then(|v| v.split('"').next())
        .and_then(|v| v.parse().ok())
        .unwrap()
    };
    // How far the point `p` lies inside the convex polygon `poly`.
    let inside = |poly: &[(f64, f64)], p: (f64, f64)| -> f64 {
      let area: f64 = (0..poly.len())
        .map(|i| {
          let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
          a.0 * b.1 - b.0 * a.1
        })
        .sum();
      (0..poly.len())
        .map(|i| {
          let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
          let len = (b.0 - a.0).hypot(b.1 - a.1).max(1e-9);
          area.signum()
            * ((b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0))
            / len
        })
        .fold(f64::MAX, f64::min)
    };
    let mut plate: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut lines_over_plate = Vec::new();
    for el in s.lines() {
      if el.starts_with("<polygon") && el.contains("fill=\"rgb(0,0,255)\"") {
        plate.push(points(el));
      } else if el.starts_with("<line ") {
        let mid = (
          f64::midpoint(attr(el, "x1"), attr(el, "x2")),
          f64::midpoint(attr(el, "y1"), attr(el, "y2")),
        );
        if plate.iter().any(|poly| inside(poly, mid) > 1.0) {
          lines_over_plate.push(el.to_string());
        }
      }
    }
    assert!(!plate.is_empty(), "the plate is drawn");
    assert!(
      lines_over_plate.is_empty(),
      "hidden outlines drawn over the plate: {lines_over_plate:?}"
    );
  }

  /// The `<line>` outline edges of `svg` longer than 50 px whose middle lies
  /// within 5 px of the middle of the yellow rod, and the position (in
  /// elements) of each, with the position of the rod's last facet.
  fn outline_over_rod(svg: &str) -> (Vec<usize>, usize) {
    let points = |el: &str| -> Vec<(f64, f64)> {
      el.split("points=\"")
        .nth(1)
        .and_then(|p| p.split('"').next())
        .unwrap_or("")
        .split_whitespace()
        .filter_map(|p| {
          let (x, y) = p.split_once(',')?;
          Some((x.parse().ok()?, y.parse().ok()?))
        })
        .collect()
    };
    let attr = |el: &str, name: &str| -> f64 {
      el.split(&format!("{name}=\""))
        .nth(1)
        .and_then(|v| v.split('"').next())
        .and_then(|v| v.parse().ok())
        .unwrap()
    };
    // The rod's facets are shaded in yellow gradients, the panels are not.
    let is_rod = |el: &str| {
      el.starts_with("<polygon")
        && (el.contains("fill=\"url(")
          || el.split("fill=\"rgb(").nth(1).is_some_and(|c| {
            let c: Vec<u32> = c
              .split(')')
              .next()
              .unwrap_or("")
              .split(',')
              .filter_map(|v| v.parse().ok())
              .collect();
            c.len() == 3 && c[2] < 100 && c[0] > 150
          }))
    };
    let elements: Vec<&str> = svg.lines().collect();
    let rod: Vec<(f64, f64)> = elements
      .iter()
      .filter(|el| is_rod(el))
      .flat_map(|el| points(el))
      .collect();
    assert!(!rod.is_empty(), "the rod is drawn");
    let center = (
      rod.iter().map(|p| p.0).sum::<f64>() / rod.len() as f64,
      rod.iter().map(|p| p.1).sum::<f64>() / rod.len() as f64,
    );
    let last_rod = elements.iter().rposition(|el| is_rod(el)).unwrap();
    let lines = elements
      .iter()
      .enumerate()
      .filter(|(_, el)| el.starts_with("<line "))
      .filter(|(_, el)| {
        let (x1, y1) = (attr(el, "x1"), attr(el, "y1"));
        let (x2, y2) = (attr(el, "x2"), attr(el, "y2"));
        let mid = (f64::midpoint(x1, x2), f64::midpoint(y1, y2));
        (x2 - x1).hypot(y2 - y1) > 50.0
          && (mid.0 - center.0).hypot(mid.1 - center.1) < 5.0
      })
      .map(|(i, _)| i)
      .collect();
    (lines, last_rod)
  }

  /// The outline of a polygon is drawn with a depth offset toward the
  /// viewer, so the edge of a panel sunk a little into a
  /// thin rod laid along it shows over the rod, as in Wolfram (the edges of
  /// an umbrella's panels run down the middle of its ribs). Regression: the
  /// edge lay a hair behind the rod's front and was painted over by it.
  /// (The rod's front lies 0.8 % of the box diagonal before the edge, within
  /// the outline's depth offset of 1 %.)
  #[test]
  fn polygon_outline_is_drawn_over_a_thin_rod_along_it() {
    let s = svg(
      "Graphics3D[{{Yellow, Cylinder[{{0, 0, 0.02}, {4, 0, 0.02}}, 0.03]}, \
       Polygon[{{0, 0, 0}, {4, 0, 0}, {4, 4, 0}, {2, 5, 0}, {0, 4, 0}}]}, \
       Boxed -> False, ViewPoint -> {0.3, -1, 3}, ImageSize -> 300]",
    );
    let (lines, last_rod) = outline_over_rod(&s);
    assert!(!lines.is_empty(), "the edge along the rod is drawn");
    assert!(
      lines.iter().all(|&i| i > last_rod),
      "edge at {lines:?} drawn before the rod's last facet at {last_rod}"
    );
  }

  /// Two panels of an open surface seen from its hollow side both turn
  /// away from the viewer, yet nothing hides the crease between them: its
  /// edge is lifted over a rod laid along it like any polygon edge.
  /// Regression: the crease was taken for an edge on the far side of a
  /// closed solid and stayed under the rod (an umbrella seen from below).
  #[test]
  fn crease_of_an_open_surface_seen_from_inside_is_drawn_over_a_rod() {
    let s = svg(
      "Graphics3D[{{Yellow, Cylinder[{{0, 0, -0.03}, {0, 4, -0.03}}, 0.05]}, \
       Polygon[{{0, 0, 0}, {0, 4, 0}, {3, 4, 1}, {3, 0, 1}}], \
       Polygon[{{0, 0, 0}, {0, 4, 0}, {-3, 4, 1}, {-3, 0, 1}}]}, \
       Boxed -> False, ViewPoint -> {0.5, -1, 3}, ImageSize -> 300]",
    );
    let (lines, last_rod) = outline_over_rod(&s);
    assert!(!lines.is_empty(), "the crease is drawn");
    assert!(
      lines.iter().all(|&i| i > last_rod),
      "crease at {lines:?} drawn before the rod's last facet at {last_rod}"
    );
  }

  /// How many of the red outline pieces of a tiled sheet lying `gap` box
  /// diagonals (along the line of sight) behind a white one of the same
  /// size are drawn over it, and how many there are.
  fn far_sheet_edges_showing(gap: f64) -> (usize, usize) {
    // Seen from straight above, so the gap is the distance between the
    // sheets. The box is so thin that its diagonal is that of its base.
    let depth = gap * 32f64.sqrt();
    let tiles = |z: f64| {
      format!(
        "Table[Polygon[{{{{i, j, {z}}}, {{i + 1, j, {z}}}, \
         {{i + 1, j + 1, {z}}}, {{i, j + 1, {z}}}}}], {{i, 0, 3}}, {{j, 0, 3}}]"
      )
    };
    let s = svg(&format!(
      "Graphics3D[{{EdgeForm[Red], {}, EdgeForm[None], {}}}, \
       Boxed -> False, ViewPoint -> {{0, 0, Infinity}}, ImageSize -> 300]",
      tiles(0.0),
      tiles(depth)
    ));
    let elements: Vec<&str> = s.lines().collect();
    let last_face = elements
      .iter()
      .rposition(|el| el.starts_with("<polygon"))
      .expect("faces");
    let red: Vec<usize> = elements
      .iter()
      .enumerate()
      .filter(|(_, el)| el.starts_with("<line") && el.contains("rgb(255,0,0)"))
      .map(|(i, _)| i)
      .collect();
    (red.iter().filter(|&&i| i > last_face).count(), red.len())
  }

  /// Polygon outlines are lifted toward the viewer by about a hundredth of
  /// the box diagonal, less than a `Line` is. Regression: they were lifted
  /// as far as a `Line`, so stretches of the far sheet's edges showed
  /// through the near sheet of a thin shell.
  #[test]
  fn edges_of_the_far_sheet_of_a_shell_stay_hidden() {
    for gap in [0.013, 0.02, 0.05] {
      let (showing, total) = far_sheet_edges_showing(gap);
      assert!(total > 0, "gap {gap}: the far sheet's edges are drawn");
      assert_eq!(showing, 0, "gap {gap}: of {total}");
    }
  }

  /// Two sheets closer together than the offset show the edges of both.
  #[test]
  fn edges_of_a_sheet_just_behind_another_show_over_it() {
    let (showing, total) = far_sheet_edges_showing(0.004);
    assert!(showing > 0, "{showing} of {total}");
  }

  /// `Axes -> Automatic` draws the three labeled axes of a 3D scene, the
  /// same as `Axes -> True` (Demonstrations often pass it to `Show`).
  /// Regression: it was ignored, leaving the box without ticks or labels.
  #[test]
  fn axes_automatic_draws_the_axes() {
    let with = |axes: &str| {
      svg(&format!(
        "Graphics3D[Sphere[], Axes -> {axes}, AxesLabel -> {{\"x\", \"y\", \"z\"}}]"
      ))
    };
    let automatic = with("Automatic");
    assert!(automatic.matches("<text").count() > 3);
    assert_eq!(automatic, with("True"));
    assert_eq!(with("False").matches("<text").count(), 0);
  }

  /// `Axes -> None` hides the axes of a 3D scene exactly like
  /// `Axes -> False`. Regression: only `False` was recognized, so the 3D
  /// plot functions (whose axes default to on) kept drawing them, and
  /// `ListPointPlot3D` / `ListLinePlot3D` ignored the option altogether.
  #[test]
  fn axes_none_hides_the_axes() {
    for plot in [
      "Graphics3D[Sphere[], Axes -> {}]",
      "Plot3D[x y, {x, 0, 1}, {y, 0, 1}, PlotPoints -> 5, Axes -> {}]",
      "ParametricPlot3D[{Cos[u] (2 + Cos[v]), Sin[u] (2 + Cos[v]), Sin[v]}, \
        {u, 0, 2 Pi}, {v, 0, 2 Pi}, PlotPoints -> 8, Axes -> {}]",
      "ParametricPlot3D[{Cos[u], Sin[u], u}, {u, 0, 6}, Axes -> {}]",
      "ListPlot3D[{{1, 2}, {3, 4}}, Axes -> {}]",
      "ListPointPlot3D[{{1, 2, 3}, {3, 4, 1}, {2, 2, 2}}, Axes -> {}]",
      "ListLinePlot3D[{{1, 2, 3}, {2, 3, 1}, {3, 1, 2}}, Axes -> {}]",
      "ContourPlot3D[x^2 + y^2 + z^2 == 1, {x, -1, 1}, {y, -1, 1}, \
        {z, -1, 1}, PlotPoints -> 6, Axes -> {}]",
      "RevolutionPlot3D[t^2, {t, 0, 1}, PlotPoints -> 6, Axes -> {}]",
    ] {
      let with = |axes: &str| svg(&plot.replace("{}", axes));
      let none = with("None");
      assert_eq!(none.matches("<text").count(), 0, "{plot}");
      assert_eq!(none, with("False"), "{plot}");
      assert!(with("True").matches("<text").count() > 3, "{plot}");
    }
  }

  /// A field that vanishes on a face of the box is all but level beside
  /// it, so linear interpolation put every crossing of an edge leaving the
  /// face on the face itself: the surface grew a fringe of triangles lying
  /// in the box's faces, far from the true surface.
  #[test]
  fn contour_plot3d_vertices_lie_on_the_surface() {
    for (plot, residual) in [
      (
        "ContourPlot3D[x (y - 3 x^2) == 0, {x, 10^-6, 1}, {y, -0.9, 1}, \
          {z, 0, 1}, PlotPoints -> 5]",
        "#[[2]] - 3 #[[1]]^2",
      ),
      (
        "ContourPlot3D[Sin[x] Sin[z] (y - Sin[x]^2 - z/4), \
          {x, 10^-6, Pi - 10^-6}, {y, -0.4, 1.9}, {z, 10^-6, 3}, \
          PlotPoints -> 6]",
        "#[[2]] - Sin[#[[1]]]^2 - #[[3]]/4",
      ),
      (
        "ContourPlot3D[x^3 + y^3 + z^3, {x, -1, 1.1}, {y, -1, 1.2}, \
          {z, -1, 1.3}, Contours -> {0.5}, PlotPoints -> 5]",
        "#[[1]]^3 + #[[2]]^3 + #[[3]]^3 - 0.5",
      ),
    ] {
      clear_state();
      let worst = interpret(&format!(
        "Max[Abs[{residual}] & /@ First[Cases[{plot}, \
          GraphicsComplex[p_, __] :> p, Infinity]]] < 0.01"
      ))
      .unwrap();
      assert_eq!(worst, "True", "{plot}");
    }
  }

  /// A surface whose field has a value on part of the box only reaches the
  /// edge of that part. Regression: every grid cell with a corner outside
  /// the domain was left out, so most of a coarsely sampled surface was
  /// missing.
  #[test]
  fn contour_plot3d_reaches_the_edge_of_the_field_domain() {
    let points = |plot: &str| {
      format!("First[Cases[{plot}, GraphicsComplex[p_, __] :> p, Infinity]]")
    };
    for (plot, extent) in [
      // A half cylinder: defined for -1 <= y <= 1 only.
      (
        "ContourPlot3D[z == 2 Sqrt[1 - y^2], {x, -3, 3}, {y, -3, 3}, \
          {z, -1, 3}, PlotPoints -> 8]",
        "{{-3, 3}, {-1, 1}, {0, 2}}",
      ),
      // A half sphere: defined on a disk that cuts across the cells.
      (
        "ContourPlot3D[x == Sqrt[4 - y^2 - z^2], {x, -3, 3}, {y, -3, 3}, \
          {z, -3, 3}, PlotPoints -> 9]",
        "{{0, 2}, {-2, 2}, {-2, 2}}",
      ),
      // The logarithm has no real value for negative x.
      (
        "ContourPlot3D[y == Log[x] + 1, {x, -1, 3}, {y, -1, 3}, \
          {z, 0, 1}, PlotPoints -> 6]",
        "{{Exp[-2], 3}, {-1, 1 + Log[3]}, {0, 1}}",
      ),
    ] {
      clear_state();
      let off = interpret(&format!(
        "Max[Abs[(MinMax /@ Transpose[{}]) - {extent}]] < 0.2",
        points(plot)
      ))
      .unwrap();
      assert_eq!(off, "True", "{plot}");
    }
    // No vertex strays from the surface either.
    clear_state();
    let plot = "ContourPlot3D[z == 2 Sqrt[1 - y^2], {x, -3, 3}, \
      {y, -3, 3}, {z, -1, 3}, PlotPoints -> 8]";
    assert_eq!(
      interpret(&format!(
        "Max[Abs[#[[3]]^2/4 + #[[2]]^2 - 1] & /@ {}] < 0.05",
        points(plot)
      ))
      .unwrap(),
      "True"
    );
  }

  /// The part of a surface next to the edge of the field's domain has no
  /// cracks: each edge of its triangles is shared by two of them, but for
  /// those on the box or on the edge of the domain.
  #[test]
  fn contour_plot3d_is_closed_at_the_edge_of_the_field_domain() {
    clear_state();
    // `Sqrt[1 - y^2]` vanishes with the domain, at y = ±1.
    let open_edges = interpret(
      "c = First[Cases[ContourPlot3D[z == 2 Sqrt[1 - y^2], {x, -3, 3}, \
         {y, -3, 3}, {z, -1, 3}, PlotPoints -> 6], _GraphicsComplex, Infinity]]; \
       pts = c[[1]]; \
       tris = Flatten[Cases[c, Polygon[t_, ___] :> t, Infinity], 1]; \
       edges = Tally[Sort /@ Flatten[Partition[#, 2, 1, 1] & /@ tris, 1]]; \
       Count[edges, {e_, 1} /; Abs[Mean[pts[[e, 1]]]] < 2.999 && \
         Abs[Mean[pts[[e, 2]]]] < 0.999]",
    )
    .unwrap();
    assert_eq!(open_edges, "0");
  }

  /// The surfaces' rims stay outlined when the plot is drawn by `Show`,
  /// though the default outline is no primitive of the plot. Regression:
  /// the outline was lost there.
  #[test]
  fn show_keeps_the_default_outline_of_contour_plot3d() {
    let black_lines = |code: &str| {
      svg(code)
        .split("<line")
        .skip(1)
        .filter(|l| l.split('>').next().unwrap().contains("rgb(0,0,0)"))
        .count()
    };
    let plot = |options: &str| {
      format!(
        "ContourPlot3D[x^2 + y^2 + z^2 == 4, {{x, -1.5, 1.5}}, \
           {{y, -1.5, 1.5}}, {{z, -1.5, 1.5}}, PlotPoints -> 6, \
           Mesh -> None{options}]"
      )
    };
    assert!(black_lines(&format!("Show[{}]", plot(""))) > 0);
    // Whichever graphic comes first, and only the plot's own outline.
    assert!(
      black_lines(&format!(
        "Show[Graphics3D[Point[{{0, 0, 0}}]], {}]",
        plot("")
      )) > 0
    );
    assert_eq!(
      black_lines(&format!("Show[{}]", plot(", BoundaryStyle -> None"))),
      0
    );
    clear_state();
    assert_eq!(
      interpret(&format!("Count[{}, _Line, Infinity]", plot(""))).unwrap(),
      "0"
    );
  }

  /// A surface is outlined where the field's domain ends as well, but not
  /// along a pole, where the field lacks a value at single points only.
  #[test]
  fn contour_plot3d_outlines_the_edge_of_the_field_domain() {
    let outlined = |plot: &str, side: &str| {
      clear_state();
      interpret(&format!(
        "c = First[Cases[{plot}, _GraphicsComplex, Infinity]]; \
         rims = Cases[c, (\"DefaultBoundary\" -> l_) :> l, Infinity]; \
         Count[Join @@ rims, e_ /; AllTrue[c[[1, e]], {side}]] > 0"
      ))
      .unwrap()
    };
    let cylinder = "ContourPlot3D[z == 2 Sqrt[1 - y^2], {x, -3, 3}, \
      {y, -3, 3}, {z, -1, 3}, PlotPoints -> 6, Mesh -> None]";
    assert_eq!(outlined(cylinder, "Abs[Abs[#[[1]]] - 3] < 0.001 &"), "True");
    assert_eq!(outlined(cylinder, "Abs[Abs[#[[2]]] - 1] < 0.001 &"), "True");
    let plane = "ContourPlot3D[y/x == 0, {x, -1, 1}, {y, -1, 2}, \
      {z, -1, 1}, PlotPoints -> 5, Mesh -> None]";
    assert_eq!(outlined(plane, "Abs[Abs[#[[1]]] - 1] < 0.001 &"), "True");
    assert_eq!(outlined(plane, "Abs[#[[1]]] < 0.01 &"), "False");
  }

  /// `TicksStyle`, `AxesStyle` and `LabelStyle` set the font family of 3D
  /// tick and axis labels. Regression: `FontFamily` was ignored there.
  #[test]
  fn axes_3d_text_takes_the_font_family_of_its_styles() {
    let plot = |options: &str| {
      svg(&format!(
        "Graphics3D[Sphere[], Axes -> True, AxesLabel -> {{u, v, w}}, {options}]"
      ))
    };
    let in_family = |s: &str, family: &str| {
      s.matches(&format!("font-family=\"{family},")).count()
    };
    let texts = plot("Boxed -> True").matches("<text").count();
    let ticks = texts - 3;

    // Nested in a `Directive`, on every tick label but no axis label.
    let s = plot("TicksStyle -> Directive[{FontFamily -> \"Arial\", 14}]");
    assert_eq!(in_family(&s, "Arial"), ticks, "{s}");
    // `LabelStyle` sets both kinds of label, `TicksStyle` wins on ticks.
    let s = plot(
      "LabelStyle -> {FontFamily -> \"Times\"}, \
       TicksStyle -> {FontFamily -> \"Arial\"}",
    );
    assert_eq!(in_family(&s, "Arial"), ticks, "{s}");
    assert_eq!(in_family(&s, "Times"), 3, "{s}");
    // One style per axis restyles that axis only: its label and ticks.
    let s =
      plot("AxesStyle -> {FontFamily -> \"Courier\", Automatic, Automatic}");
    let courier = in_family(&s, "Courier");
    assert!(courier > 1 && courier < ticks, "{courier}: {s}");
  }

  #[test]
  fn scaled_polygon_coordinates_use_the_scene_bounds() {
    assert_eq!(
      svg(
        "Graphics3D[Polygon[{Scaled[{0, 0, 0}], Scaled[{1, 0, 0}], Scaled[{0, 1, 1}]}], PlotRange -> {{2, 4}, {3, 7}, {-2, 2}}, Lighting -> None]"
      ),
      svg(
        "Graphics3D[Polygon[{{2, 3, -2}, {4, 3, -2}, {2, 7, 2}}], PlotRange -> {{2, 4}, {3, 7}, {-2, 2}}, Lighting -> None]"
      )
    );
  }

  /// A polygon whose vertices all coincide (an arrow scaled to zero
  /// length) draws nothing, neither a face nor an outline dot, but still
  /// counts towards the scene's extent. Regression: it was drawn as a
  /// stroked dot.
  #[test]
  fn polygon_with_coincident_vertices_is_not_drawn() {
    for n in 3..=7 {
      let pts = vec!["{1, 2, 3}"; n].join(", ");
      let s = svg(&format!(
        "Graphics3D[{{Polygon[{{{pts}}}]}}, PlotRange -> {{{{-6, 6}}, {{-2, 2}}, {{-2, 4}}}}, Boxed -> False]"
      ));
      assert_eq!(polygon_count(&s), 0, "{s}");
      // Several such polygons in one primitive are dropped alike.
      let s = svg(&format!(
        "Graphics3D[{{Polygon[{{{{{pts}}}, {{{pts}}}}}]}}, Boxed -> False]"
      ));
      assert_eq!(polygon_count(&s), 0, "{s}");
    }
    // It still widens the scene: the remaining triangle is drawn smaller.
    let tri = "Polygon[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}]";
    assert_ne!(
      svg(&format!(
        "Graphics3D[{{{tri}, Polygon[{{{{5, 5, 5}}, {{5, 5, 5}}, {{5, 5, 5}}}}]}}]"
      )),
      svg(&format!("Graphics3D[{{{tri}}}]"))
    );
    // A real polygon with a repeated vertex is still drawn.
    let s = svg(
      "Graphics3D[Polygon[{{0, 0, 0}, {0, 0, 0}, {1, 0, 0}, {0, 1, 0}}], Boxed -> False]",
    );
    assert!(polygon_count(&s) > 0, "{s}");
  }

  /// `EdgeForm[{}]` gives an empty list of edge directives, which draws
  /// the faces without outlines just like `EdgeForm[]`. Regression: the
  /// empty list kept the default dark edges around translucent faces.
  #[test]
  fn edge_form_with_empty_directive_list_draws_no_edges() {
    for prims in [
      "Polygon[{{0, 0, 0}, {1, 0, 0}, {0, 1, 1}}]",
      "Opacity[0.3], LightGray, Polygon[{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}}, {{0, 0, 1}, {1, 0, 1}, {1, 1, 1}}}]",
      "Cuboid[{0, 0, 0}, {1, 2, 3}]",
    ] {
      let no_edges = svg(&format!("Graphics3D[{{EdgeForm[], {prims}}}]"));
      assert_eq!(
        svg(&format!("Graphics3D[{{EdgeForm[{{}}], {prims}}}]")),
        no_edges,
        "{prims}"
      );
      assert_ne!(
        svg(&format!("Graphics3D[{{{prims}}}]")),
        no_edges,
        "{prims}"
      );
    }
  }

  #[test]
  fn uniform_vertex_opacity_is_applied_to_the_polygon() {
    assert_eq!(
      svg(
        "Graphics3D[{EdgeForm[], Polygon[{{0, 0, 0}, {1, 0, 0}, {0, 1, 1}}, VertexColors -> {Directive[Opacity[0.25], Red], Directive[Opacity[0.25], Green], Directive[Opacity[0.25], Blue]}]}, Lighting -> None]"
      ),
      svg(
        "Graphics3D[{EdgeForm[], Opacity[0.25], Polygon[{{0, 0, 0}, {1, 0, 0}, {0, 1, 1}}, VertexColors -> {Red, Green, Blue}]}, Lighting -> None]"
      )
    );
  }

  /// A solid wholly inside an opaque sphere or capped cylinder can never be
  /// seen, so it draws nothing. Regression: a two-tone ball (a sphere just
  /// inside another, offset a little) showed the inner sphere's facet
  /// seams streaking across the outer one where the painter's sort
  /// interleaved them.
  #[test]
  fn solid_inside_an_opaque_solid_draws_nothing() {
    let outer = svg("Graphics3D[{Sphere[{0, 0, 0}, 1]}, Boxed -> False]");
    let nested = svg(
      "Graphics3D[{Sphere[{0, 0, 0}, 1], Red, Sphere[{0, 0, 0.1}, 0.5], \
       Cylinder[{{0, -0.3, 0}, {0, 0.3, 0}}, 0.2]}, Boxed -> False]",
    );
    assert_eq!(polygon_count(&nested), polygon_count(&outer));

    let cylinder =
      svg("Graphics3D[{Cylinder[{{0, -1, 0}, {0, 1, 0}}, 1]}, Boxed -> False]");
    let in_cylinder = svg(
      "Graphics3D[{Cylinder[{{0, -1, 0}, {0, 1, 0}}, 1], Red, \
       Sphere[{0, 0.2, 0}, 0.5]}, Boxed -> False]",
    );
    assert_eq!(polygon_count(&in_cylinder), polygon_count(&cylinder));
  }

  /// How jagged the outline of an SVG's polygons is: the longest edge of
  /// the convex hull of every point they draw, relative to the hull's mean
  /// radius. A regular n-gon scores `2 sin(pi/n)`.
  fn outline_roughness(svg: &str) -> f64 {
    let mut pts: Vec<(f64, f64)> = svg
      .split("<polygon points=\"")
      .skip(1)
      .filter_map(|s| s.split('"').next())
      .flat_map(|s| s.split_whitespace())
      .filter_map(|p| {
        let (x, y) = p.split_once(',')?;
        Some((x.parse().ok()?, y.parse().ok()?))
      })
      .collect();
    pts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    pts.dedup();
    let cross = |o: (f64, f64), a: (f64, f64), b: (f64, f64)| {
      (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    // Andrew's monotone chain: lower hull, then upper hull.
    let mut hull: Vec<(f64, f64)> = Vec::new();
    for pass in 0..2 {
      let start = hull.len();
      let seq: Vec<(f64, f64)> = if pass == 0 {
        pts.clone()
      } else {
        pts.iter().rev().copied().collect()
      };
      for p in seq {
        while hull.len() >= start + 2
          && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
        {
          hull.pop();
        }
        hull.push(p);
      }
      hull.pop();
    }
    let n = hull.len() as f64;
    let cx = hull.iter().map(|p| p.0).sum::<f64>() / n;
    let cy = hull.iter().map(|p| p.1).sum::<f64>() / n;
    let r = hull
      .iter()
      .map(|p| ((p.0 - cx).powi(2) + (p.1 - cy).powi(2)).sqrt())
      .sum::<f64>()
      / n;
    let longest = (0..hull.len())
      .map(|i| {
        let (a, b) = (hull[i], hull[(i + 1) % hull.len()]);
        ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
      })
      .fold(0.0, f64::max);
    longest / r
  }

  /// An opaque sphere is tessellated about the line of sight, so its
  /// outline is its finely divided equator from any view direction — in a
  /// lone-sphere scene and in one with many spheres. Regression: in a
  /// scene of a few hundred spheres the larger ones came out as visibly
  /// jagged 12-gons with saw-toothed intersections, and a lone sphere's
  /// outline was a slanted cut through its latitude bands.
  #[test]
  fn opaque_sphere_outline_is_round_from_any_view() {
    for view in ["{1.3, -2.4, 2}", "{0, 0, 10}", "{3, -1, 0.5}"] {
      let lone = svg(&format!(
        "Graphics3D[Sphere[{{0, 0, 0}}, 1], Boxed -> False, \
         ViewPoint -> {view}]"
      ));
      let rough = outline_roughness(&lone);
      // A 48-gon scores 0.131; the slanted cut scored 0.18.
      assert!(
        rough < 0.15,
        "{view}: lone sphere outline roughness {rough}"
      );
    }
    // Many spheres: small ones floating in front of a large one stay
    // inside its outline, which is still round.
    let crowd = svg(
      "Graphics3D[{Sphere[{0, 0, 0}, 1], Table[Sphere[1.3 {0.94, -0.31, \
       0.16} + 0.04 {Mod[i, 7] - 3, Mod[i, 5] - 2, Mod[i, 3] - 1}, 0.05], \
       {i, 40}]}, Boxed -> False, ViewPoint -> {3, -1, 0.5}]",
    );
    let rough = outline_roughness(&crowd);
    // A 36-gon scores 0.174.
    assert!(rough < 0.2, "crowded sphere outline roughness {rough}");
  }

  /// A see-through sphere is tessellated about the line of sight like an
  /// opaque one, so its near and far halves meet on the outline: seen
  /// head-on, its facets' corners lie on a few rings around the center,
  /// the outermost being the finely divided equator. Regression: only
  /// opaque spheres were, so a translucent one was cut along a slanted,
  /// saw-toothed path through its latitude bands, whose facets, lit half
  /// from the front and half from behind, showed as a jagged rim.
  #[test]
  fn translucent_sphere_halves_meet_on_its_outline() {
    for view in ["{1.3, -2.4, 2}", "{0, 0, 10}", "{3, -1, 0.5}"] {
      for opacity in ["0.2", "0.6"] {
        let s = svg(&format!(
          "Graphics3D[{{Opacity[{opacity}], Sphere[]}}, Boxed -> False, \
           ViewPoint -> {view}]"
        ));
        let pts: Vec<(f64, f64)> = s
          .split("<polygon points=\"")
          .skip(1)
          .filter_map(|p| p.split('"').next())
          .flat_map(|p| p.split_whitespace())
          .filter_map(|p| {
            let (x, y) = p.split_once(',')?;
            Some((x.parse().ok()?, y.parse().ok()?))
          })
          .collect();
        let span = |f: fn(&(f64, f64)) -> f64| {
          let v = pts.iter().map(f);
          (
            v.clone().fold(f64::MAX, f64::min),
            v.fold(f64::MIN, f64::max),
          )
        };
        let ((x0, x1), (y0, y1)) = (span(|p| p.0), span(|p| p.1));
        let (cx, cy) = (f64::midpoint(x0, x1), f64::midpoint(y0, y1));
        let radius = (x1 - x0).max(y1 - y0) / 2.0;
        let dist =
          |p: &(f64, f64)| ((p.0 - cx).powi(2) + (p.1 - cy).powi(2)).sqrt();
        // Corner distances from the center, in hundredths of the radius.
        let mut rings: Vec<i64> = pts
          .iter()
          .map(|p| (100.0 * dist(p) / radius).round() as i64)
          .collect();
        rings.sort_unstable();
        rings.dedup();
        // A slanted latitude/longitude mesh spreads its corners over
        // nearly every distance.
        assert!(
          rings.len() < 40,
          "{view}, opacity {opacity}: corners on {} rings",
          rings.len()
        );
        // The outline is the equator, not a coarse cut.
        let mut rim: Vec<(i64, i64)> = pts
          .iter()
          .filter(|p| dist(p) > 0.985 * radius)
          .map(|p| ((p.0 * 10.0).round() as i64, (p.1 * 10.0).round() as i64))
          .collect();
        rim.sort_unstable();
        rim.dedup();
        assert!(
          rim.len() >= 48,
          "{view}, opacity {opacity}: {} corners on the outline",
          rim.len()
        );
      }
    }
  }

  /// Only the part of a sphere poking out of another stays; a see-through
  /// enclosing solid hides nothing.
  #[test]
  fn solid_culling_keeps_visible_and_see_through_parts() {
    let outer = svg("Graphics3D[{Sphere[{0, 0, 0}, 1]}, Boxed -> False]");
    let poking = svg(
      "Graphics3D[{Sphere[{0, 0, 0}, 1], Red, Sphere[{0, 0, 0.6}, 0.5]}, \
       Boxed -> False]",
    );
    assert!(polygon_count(&poking) > polygon_count(&outer));
    assert!(fills(&poking).iter().any(|f| {
      let c: Vec<u8> =
        f.split(',').filter_map(|v| v.parse::<u8>().ok()).collect();
      c.len() == 3 && c[0] > 2 * c[1].max(c[2]).max(1)
    }));

    let glass =
      svg("Graphics3D[{Opacity[0.5], Sphere[{0, 0, 0}, 1]}, Boxed -> False]");
    let glass_nested = svg(
      "Graphics3D[{Opacity[0.5], Sphere[{0, 0, 0}, 1], Opacity[1], Red, \
       Sphere[{0, 0, 0}, 0.5]}, Boxed -> False]",
    );
    assert!(polygon_count(&glass_nested) > polygon_count(&glass));
  }

  #[test]
  fn ellipsoid_with_semi_axes_is_drawn() {
    let s = svg("Graphics3D[Ellipsoid[{0, 0, 0}, {2, 1, 0.5}]]");
    assert!(polygon_count(&s) > 100, "got: {s}");
  }

  #[test]
  fn ellipsoid_with_covariance_matrix_is_drawn() {
    let s = svg(
      "Graphics3D[Ellipsoid[{0, 0, 0}, {{4, 1, 0}, {1, 1, 0}, {0, 0, 0.25}}]]",
    );
    assert!(polygon_count(&s) > 100, "got: {s}");
  }

  // An ellipsoid with semi-axes {a, b, c} is the unit sphere scaled per
  // axis, so both pictures are the same.
  #[test]
  fn ellipsoid_matches_scaled_sphere() {
    assert_eq!(
      svg("Graphics3D[Ellipsoid[{1, 2, 3}, {2, 1, 0.5}]]"),
      svg(
        "Graphics3D[Translate[Scale[Sphere[{0, 0, 0}, 1], {2, 1, 0.5}, \
         {0, 0, 0}], {1, 2, 3}]]"
      )
    );
  }

  #[test]
  fn parallelepiped_draws_its_six_faces() {
    let s = svg(
      "Graphics3D[Parallelepiped[{0, 0, 0}, {{1, 0, 0}, {0.5, 1, 0}, \
       {0, 0.3, 1}}]]",
    );
    assert!(polygon_count(&s) >= 6, "got: {s}");
  }

  #[test]
  fn parallelepiped_is_the_matching_hexahedron() {
    assert_eq!(
      svg(
        "Graphics3D[Parallelepiped[{0, 0, 0}, {{1, 0, 0}, {0.5, 1, 0}, \
         {0, 0.3, 1}}]]"
      ),
      svg(
        "Graphics3D[Hexahedron[{{0, 0, 0}, {1, 0, 0}, {1.5, 1, 0}, \
         {0.5, 1, 0}, {0, 0.3, 1}, {1, 0.3, 1}, {1.5, 1.3, 1}, \
         {0.5, 1.3, 1}}]]"
      )
    );
  }

  #[test]
  fn simplex_of_four_points_is_a_tetrahedron() {
    assert_eq!(
      svg("Graphics3D[Simplex[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}]]"),
      svg(
        "Graphics3D[Tetrahedron[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, \
         {0, 0, 1}}]]"
      )
    );
  }

  #[test]
  fn simplex_of_three_points_is_a_triangle() {
    assert_eq!(
      svg("Graphics3D[Simplex[{{0, 0, 0}, {1, 0, 0}, {0, 1, 1}}]]"),
      svg("Graphics3D[Triangle[{{0, 0, 0}, {1, 0, 0}, {0, 1, 1}}]]")
    );
  }

  #[test]
  fn simplex_of_two_points_is_a_line() {
    assert_eq!(
      svg("Graphics3D[Simplex[{{0, 0, 0}, {1, 1, 1}}]]"),
      svg("Graphics3D[Line[{{0, 0, 0}, {1, 1, 1}}]]")
    );
  }

  #[test]
  fn capsule_shape_is_drawn() {
    let s = svg("Graphics3D[CapsuleShape[{{0, 0, 0}, {1, 1, 1}}, 0.3]]");
    assert!(polygon_count(&s) > 100, "got: {s}");
  }

  /// The solid head of `Arrow[Tube[…]]` is sized by the scene's box (the
  /// diagonal of its `PlotRange`), not by the arrow itself: a short axis
  /// arrow in a large scene keeps a visible head. The head is drawn
  /// without a rim round its base.
  #[test]
  fn arrow_tube_head_is_sized_by_the_scene() {
    let d = 0.05 * 3f64.sqrt() * 4.0;
    let range = "PlotRange -> {{-2, 2}, {-2, 2}, {-2, 2}}";
    assert_eq!(
      svg(&format!(
        "Graphics3D[{{Arrow[Tube[{{{{0, 0, 0}}, {{1, 0, 0}}}}, 0.01]]}}, {range}]"
      )),
      svg(&format!(
        "Graphics3D[{{Tube[{{{{0, 0, 0}}, {{{b}, 0, 0}}}}, 0.01], \
         EdgeForm[], Cone[{{{{{b}, 0, 0}}, {{1, 0, 0}}}}, {r}]}}, {range}]",
        b = 1.0 - d,
        r = 0.22 * d
      ))
    );
  }

  /// A `Tube` without a radius is as thick as a fixed fraction (0.0035) of
  /// the diagonal of the scene's box, not of its own curve.
  #[test]
  fn tube_default_radius_is_sized_by_the_scene() {
    let r = 0.0035 * 3f64.sqrt() * 4.0;
    let range = "PlotRange -> {{-2, 2}, {-2, 2}, {-2, 2}}";
    assert_eq!(
      svg(&format!(
        "Graphics3D[Tube[{{{{0, 0, 0}}, {{1, 0, 0}}}}], {range}]"
      )),
      svg(&format!(
        "Graphics3D[Tube[{{{{0, 0, 0}}, {{1, 0, 0}}}}, {r}], {range}]"
      ))
    );
  }

  /// `Tube[pts, r, VertexColors -> {c1, c2}]` blends the colors along the
  /// tube in twelve steps per segment, each the mean of the colors at its
  /// two ends. Regression: the option was ignored, so the gradient bonds of
  /// a crystal-structure Demonstration came out in the plain (black) color.
  #[test]
  fn tube_vertex_colors_blend_along_the_tube() {
    let s = svg(
      "Graphics3D[{Black, Tube[{{0, 0, 0}, {1, 0, 0}}, 0.1, \
       VertexColors -> {Red, Blue}]}, Lighting -> {{\"Ambient\", White}}]",
    );
    let mut expected: std::collections::BTreeSet<String> = (0..12)
      .map(|k| {
        let f = f64::from(2 * k + 1) / 24.0;
        let (r, b) = ((255.0 * (1.0 - f)).round(), (255.0 * f).round());
        format!("{r},0,{b}")
      })
      .collect();
    expected.insert("255,255,255".to_string());
    assert_eq!(fills(&s), expected);
  }

  /// Every segment of a longer tube blends between the colors of its own
  /// two points.
  #[test]
  fn tube_vertex_colors_blend_per_segment() {
    let s = svg(
      "Graphics3D[{Tube[{{0, 0, 0}, {1, 0, 0}, {2, 0, 0}}, 0.1, \
       VertexColors -> {Red, Green, Blue}]}, \
       Lighting -> {{\"Ambient\", White}}]",
    );
    let colors = fills(&s);
    assert_eq!(colors.len(), 25, "got: {colors:?}");
    for color in ["244,11,0", "11,244,0", "0,244,11", "0,11,244"] {
      assert!(colors.contains(color), "missing {color} in {colors:?}");
    }
  }

  /// A vertex color may be a list of directives (`{Specularity[…], color}`);
  /// its color is the one used.
  #[test]
  fn tube_vertex_colors_accept_directive_lists() {
    let tube = |colors: &str| {
      svg(&format!(
        "Graphics3D[{{Specularity[White, 100], Tube[{{{{0, 0, 0}}, \
         {{1, 1, 1}}}}, 0.1, VertexColors -> {colors}]}}]"
      ))
    };
    assert_eq!(
      tube("{{Specularity[White, 100], Red}, {Specularity[White, 100], Blue}}"),
      tube("{Red, Blue}")
    );
  }

  /// Options after the curve are not mistaken for the radius: a
  /// `VertexColors` tube without one keeps the default thickness.
  /// Regression: the rule was read as a radius of zero, so nothing was
  /// drawn.
  #[test]
  fn tube_option_is_not_read_as_the_radius() {
    let r = 0.0035 * 3f64.sqrt() * 4.0;
    let range = "PlotRange -> {{-2, 2}, {-2, 2}, {-2, 2}}";
    let tube = |radius: &str| {
      svg(&format!(
        "Graphics3D[Tube[{{{{0, 0, 0}}, {{1, 0, 0}}}}{radius}, \
         VertexColors -> {{Red, Blue}}], {range}]"
      ))
    };
    assert!(polygon_count(&tube("")) > 100);
    assert_eq!(tube(""), tube(&format!(", {r}")));
  }

  /// A `VertexColors` list that does not match the points is ignored, as
  /// for a line: the tube keeps its plain color.
  #[test]
  fn tube_vertex_colors_of_the_wrong_length_are_ignored() {
    let tube = |opts: &str| {
      svg(&format!(
        "Graphics3D[{{Orange, Tube[{{{{0, 0, 0}}, {{1, 1, 1}}}}, 0.1{opts}]}}]"
      ))
    };
    assert_eq!(tube(", VertexColors -> {Red, Green, Blue}"), tube(""));
  }

  /// Every edge of a wireframe drawn as separate radius-less tubes (here
  /// through a `GraphicsComplex`) is equally thick, however long it is.
  /// Regression: each two-point tube took a hundredth of its own length,
  /// so the edges of a tube icosahedron came out as hairlines.
  #[test]
  fn tube_default_radius_is_shared_by_tubes_of_any_length() {
    let r = 0.0035 * 3f64.sqrt() * 4.0;
    let range = "PlotRange -> {{-2, 2}, {-2, 2}, {-2, 2}}";
    let pts = "{{0, 0, 0}, {1.5, 0, 0}, {0, 0.2, 0}}";
    assert_eq!(
      svg(&format!(
        "Graphics3D[GraphicsComplex[{pts}, Tube[{{{{1, 2}}, {{1, 3}}}}]], \
         {range}]"
      )),
      svg(&format!(
        "Graphics3D[GraphicsComplex[{pts}, \
         {{Tube[{{1, 2}}, {r}], Tube[{{1, 3}}, {r}]}}], {range}]"
      ))
    );
  }

  /// The head covers the last stretch of the curve measured along it, so a
  /// finely sampled curve (an arc) still gets a full-size head instead of
  /// one clipped to its last tiny segment.
  #[test]
  fn arrow_tube_head_spans_several_segments() {
    let len = 0.1 * 3f64.sqrt() * 4.0;
    let range = "PlotRange -> {{-2, 2}, {-2, 2}, {-2, 2}}";
    assert_eq!(
      svg(&format!(
        "Graphics3D[{{Arrowheads[0.1], Arrow[Tube[{{{{0, 0, 0}}, \
         {{0.5, 0, 0}}, {{0.75, 0, 0}}, {{1, 0, 0}}}}, 0.01]]}}, {range}]"
      )),
      svg(&format!(
        "Graphics3D[{{Tube[{{{{0, 0, 0}}, {{{b}, 0, 0}}}}, 0.01], \
         EdgeForm[], Cone[{{{{{b}, 0, 0}}, {{1, 0, 0}}}}, {r}]}}, {range}]",
        b = 1.0 - len,
        r = 0.22 * len
      ))
    );
  }

  /// `Arrow[Tube[BSplineCurve[…], r]]` runs the tube along the sampled
  /// spline and caps it with a solid head at the curve's end, like an
  /// arrow along an explicit point list. Regression: the spline fell
  /// through to a plain `Tube`, so the curved arrow had no head.
  #[test]
  fn arrow_tube_along_a_bspline_curve_has_a_head() {
    let range = "PlotRange -> {{-2, 2}, {-2, 2}, {-2, 2}}";
    let pts = "{{1, 0, 0}, {0, 1, 0}, {-1, 0, 0}, {0, -1, 0}}";
    let arrow = svg(&format!(
      "Graphics3D[Arrow[Tube[BSplineCurve[{pts}], 0.02]], {range}]"
    ));
    let tube = svg(&format!(
      "Graphics3D[Tube[BSplineCurve[{pts}], 0.02], {range}]"
    ));
    assert_ne!(arrow, tube);
    // A radius written in the curve (`BSplineCurve[pts, r]`) is the
    // tube's radius, as for a plain `Tube`.
    assert_eq!(
      arrow,
      svg(&format!(
        "Graphics3D[Arrow[Tube[BSplineCurve[{pts}, 0.02]]], {range}]"
      ))
    );
  }

  /// `Text[expr, {p1, p2, …}]` with a list of points as its position
  /// labels the first point. Regression: the label was dropped.
  #[test]
  fn text_at_a_point_list_is_anchored_at_the_first_point() {
    let range = "PlotRange -> {{-2, 2}, {-2, 2}, {-2, 2}}";
    let at_list = svg(&format!(
      "Graphics3D[{{Sphere[], Text[\"F\", {{{{1, 0, 1}}, {{2, 1, 0}}}}, \
       {{0, -2}}]}}, {range}]"
    ));
    let at_point = svg(&format!(
      "Graphics3D[{{Sphere[], Text[\"F\", {{1, 0, 1}}, {{0, -2}}]}}, \
       {range}]"
    ));
    assert!(at_list.contains(">F<"), "{at_list}");
    assert_eq!(at_list, at_point);
  }

  /// `Style[Text[…], Italic]` (the style outside the `Text`) slants the
  /// label, as `Style[…, Bold]` makes it bold.
  #[test]
  fn styled_text_label_font_face() {
    let s = svg("Graphics3D[{Style[Text[\"X\", {0, 0, 0}], 17, Italic]}]");
    assert!(s.contains("font-style=\"italic\""), "got: {s}");
    let s = svg("Graphics3D[{Style[Text[\"X\", {0, 0, 0}], Bold]}]");
    assert!(s.contains("font-weight=\"bold\""), "got: {s}");
    let s =
      svg("Graphics3D[{Style[Text[\"X\", {0, 0, 0}], FontSlant -> Italic]}]");
    assert!(s.contains("font-style=\"italic\""), "got: {s}");
  }

  /// Regression: a `Row` label holding a fraction (a quotient, or a string
  /// whose inline box notation stacks one) was broken over several lines of
  /// text — `x = a` above `b`, or the fraction flattened to `a/b` with the
  /// row pushed a line up onto its neighbor. It is laid out as boxes, the
  /// fraction stacked in line with the row's other parts, as in `Graphics`.
  #[test]
  fn row_text_label_stacks_its_fraction_inline() {
    for label in [
      "Row[{\"k = \", u/v}]",
      "Style[Row[{\"k = \", \"\\!\\(\\*FractionBox[\\(u\\), \\(v\\)]\\)\"}], 20, Bold]",
    ] {
      let s = svg(&format!("Graphics3D[{{Text[{label}, {{0, 0, 0}}]}}]"));
      // One nested picture: the lead-in, then `u` over a bar over `v`.
      let pic =
        &s[s.find("<svg x=").unwrap_or_else(|| panic!("{label}: {s}"))..];
      let k = pic
        .find(">k = </text>")
        .unwrap_or_else(|| panic!("{label}: {s}"));
      let u = pic
        .find(">u</text>")
        .unwrap_or_else(|| panic!("{label}: {s}"));
      let bar = pic.find("<line ").unwrap_or_else(|| panic!("{label}: {s}"));
      let v = pic
        .find(">v</text>")
        .unwrap_or_else(|| panic!("{label}: {s}"));
      assert!(k < u && u < bar && bar < v, "{label}: {s}");
      assert!(!s.contains("<tspan x="), "{label}: {s}");
    }
    let bold =
      svg("Graphics3D[{Text[Style[Row[{\"k = \", u/v}], Bold], {0, 0, 0}]}]");
    assert!(bold.contains("font-weight=\"bold\""), "{bold}");
  }

  /// An accent over a label's base (`\!\(\*OverscriptBox[\(T\), \(^\)]\)`)
  /// is drawn as its combining mark on the base (`T̂`, `x̃`), not as a
  /// superscript beside it; a non-accent overscript is stacked above it.
  #[test]
  fn accent_overscript_text_label_is_a_combining_mark() {
    for (over, mark) in
      [("^", '\u{0302}'), ("~", '\u{0303}'), (".", '\u{0307}')]
    {
      let s = svg(&format!(
        "Graphics3D[{{Text[\"\\!\\(\\*OverscriptBox[\\(T\\), \\({over}\\)]\\)\", \
         {{0, 0, 0}}]}}]"
      ));
      assert!(s.contains(&format!(">T{mark}</text>")), "{over}: {s}");
      assert!(!s.contains("baseline-shift"), "{over}: {s}");
    }
    let s = svg(
      "Graphics3D[{Text[\"\\!\\(\\*OverscriptBox[\\(T\\), \\(k\\)]\\)\", \
       {0, 0, 0}]}]",
    );
    assert!(s.contains("data-stack=\"over\""), "got: {s}");
    assert!(!s.contains("baseline-shift=\"super\""), "got: {s}");
  }

  /// `BaseStyle` acts like a `Style` round the whole scene: a size (bare or
  /// as `FontSize -> n`) and a font face reach every `Text` label, also
  /// through `Show`, while a label's own size still wins.
  #[test]
  fn base_style_sizes_and_styles_text_labels() {
    for expr in [
      "Graphics3D[{Text[\"X\", {0, 0, 0}]}, BaseStyle -> 14]",
      "Graphics3D[{Text[\"X\", {0, 0, 0}]}, BaseStyle -> {14}]",
      "Graphics3D[{Text[\"X\", {0, 0, 0}]}, BaseStyle -> {FontSize -> 14}]",
      "Show[Graphics3D[{Text[\"X\", {0, 0, 0}]}], BaseStyle -> 14]",
    ] {
      let s = svg(expr);
      assert!(s.contains("font-size=\"14.0\""), "{expr}: {s}");
      assert!(!s.contains("font-size=\"12.0\""), "{expr}: {s}");
    }
    let s =
      svg("Graphics3D[{Style[Text[\"X\", {0, 0, 0}], 20]}, BaseStyle -> 14]");
    assert!(s.contains("font-size=\"20.0\""), "got: {s}");
    let s = svg("Graphics3D[{Text[\"X\", {0, 0, 0}]}, BaseStyle -> {Bold}]");
    assert!(s.contains("font-weight=\"bold\""), "got: {s}");
    let s = svg("Graphics3D[{Text[\"X\", {0, 0, 0}]}, BaseStyle -> {}]");
    assert!(s.contains("font-size=\"12.0\""), "got: {s}");
  }

  /// A bare `FontSize -> n` (or `FontWeight -> Bold`) directive in the
  /// primitive list styles the `Text` labels after it, scoped to its list.
  #[test]
  fn font_size_directive_in_primitive_list() {
    let s = svg("Graphics3D[{FontSize -> 20, Text[\"X\", {0, 0, 0}]}]");
    assert!(s.contains("font-size=\"20.0\""), "got: {s}");
    assert!(!s.contains("font-size=\"12.0\""), "got: {s}");
    let s = svg(
      "Graphics3D[{{FontSize -> 20, Text[\"X\", {0, 0, 0}]}, \
       Text[\"Y\", {1, 1, 1}]}]",
    );
    assert!(s.contains("font-size=\"20.0\""), "got: {s}");
    assert!(s.contains("font-size=\"12.0\""), "got: {s}");
    let s = svg("Graphics3D[{FontWeight -> Bold, Text[\"X\", {0, 0, 0}]}]");
    assert!(s.contains("font-weight=\"bold\""), "got: {s}");
  }

  /// `Style[Text[…], FontSize -> n]` sizes the label like `Style[…, n]`.
  #[test]
  fn styled_text_label_font_size_rule() {
    let s = svg("Graphics3D[{Style[Text[\"X\", {0, 0, 0}], FontSize -> 18]}]");
    assert!(s.contains("font-size=\"18.0\""), "got: {s}");
  }

  #[test]
  fn arrow_tube_is_drawn() {
    let s = svg(
      "Graphics3D[{Orange, Arrow[Tube[{{0, 0, 0}, {1, 1, 0}, {1, 1, 1}}, \
       0.05]]}]",
    );
    assert!(polygon_count(&s) > 100);
  }

  /// A `Dynamic[x]` nested inside a primitive's coordinates
  /// (`Cuboid[{0.5 + Dynamic[3], …}, …]`, as `Dynamic[s] {i, j, k}`
  /// produces) or a directive's arguments (`Hue[Dynamic[h], 1, 1]`) is
  /// drawn at its current value — the same picture as the plain numbers,
  /// not a malformed cuboid that falls back to the unit cube.
  #[test]
  fn nested_dynamic_coordinates_and_colors_are_drawn_at_their_values() {
    let with_dynamic = svg(
      "Graphics3D[Table[{Hue[Dynamic[0.3] i, Dynamic[0.8], 1], \
       Cuboid[Dynamic[3] {i, 0, 0} - Dynamic[0.5]/2, \
       Dynamic[3] {i, 0, 0} + Dynamic[0.5]/2]}, {i, 3}], Boxed -> False]",
    );
    let plain = svg(
      "Graphics3D[Table[{Hue[0.3 i, 0.8, 1], \
       Cuboid[3 {i, 0, 0} - 0.5/2, 3 {i, 0, 0} + 0.5/2]}, {i, 3}], \
       Boxed -> False]",
    );
    assert_eq!(with_dynamic, plain);
    assert_eq!(polygon_count(&plain), polygon_count(&with_dynamic));
    assert!(fills(&with_dynamic).len() >= 3, "{with_dynamic}");
  }

  /// A `Cylinder` or `Cone` of radius zero has no area: Wolfram draws
  /// nothing for it, also where the plot range cuts it, while it still
  /// counts toward the automatic plot range. Regression: its facets were
  /// stroked as a hairline along its axis (the last disk of a stack whose
  /// radii `Sin[i Pi/n]` reach `Sin[Pi] = 0`).
  #[test]
  fn zero_radius_cylinder_and_cone_draw_nothing() {
    let range = "PlotRange -> {{-2, 2}, {-2, 2}, {0, 3.3}}";
    let alone = svg(&format!("Graphics3D[Sphere[{{0, 0, 2}}], {range}]"));
    for solid in [
      "Cylinder[{{0, 0, 0}, {0, 0, 1}}, 0]",
      "Cylinder[{{0, 0, 2.9}, {0, 0, 3.4}}, {0.}]",
      "Cone[{{1, 0, 0}, {1, 0, 1}}, 0]",
    ] {
      let s = svg(&format!(
        "Graphics3D[{{{solid}, Sphere[{{0, 0, 2}}]}}, {range}]"
      ));
      assert_eq!(s, alone, "{solid}");
    }
    // The empty solid still widens the automatic plot range.
    let tall =
      svg("Graphics3D[{Cylinder[{{0, 0, 0}, {0, 0, 5}}, 0], Sphere[]}]");
    let ball = svg("Graphics3D[Sphere[]]");
    assert_ne!(
      tall.lines().next().unwrap(),
      ball.lines().next().unwrap(),
      "{tall}"
    );
  }
}

/// A `Line` is drawn with a depth offset toward the viewer, like the
/// Wolfram front end draws it: a curve lying a little inside a solid (a
/// profile curve through the stack of disks approximating its solid of
/// revolution) stays on top of it, while one deep inside stays hidden.
mod line_depth_offset {
  use super::*;

  /// How many of the red line pieces of `s` a face painted after them
  /// covers at its midpoint, and how many pieces there are.
  fn red_pieces_covered(s: &str) -> (usize, usize) {
    let number = |text: &str| text.parse::<f64>().expect("number");
    let attr = |line: &str, name: &str| {
      line
        .split(&format!(" {name}=\""))
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .map(str::to_string)
    };
    let inside = |poly: &[(f64, f64)], (x, y): (f64, f64)| {
      let mut odd = false;
      for (i, &(x1, y1)) in poly.iter().enumerate() {
        let (x2, y2) = poly[(i + 1) % poly.len()];
        if (y1 > y) != (y2 > y) && x < x1 + (y - y1) * (x2 - x1) / (y2 - y1) {
          odd = !odd;
        }
      }
      odd
    };
    let points = |text: &str| -> Vec<(f64, f64)> {
      text
        .split_whitespace()
        .map(|p| {
          let (x, y) = p.split_once(',').expect("point");
          (number(x), number(y))
        })
        .collect()
    };
    // The midpoints of the red pieces drawn so far, and which are covered.
    let mut pieces: Vec<((f64, f64), bool)> = Vec::new();
    for line in s.lines() {
      let red = line.contains("stroke=\"rgb(255,0,0)\"");
      if red && line.starts_with("<line") {
        let [x1, y1, x2, y2] = ["x1", "y1", "x2", "y2"]
          .map(|name| number(&attr(line, name).expect("coordinate")));
        pieces.push(((f64::midpoint(x1, x2), f64::midpoint(y1, y2)), false));
      } else if red && line.starts_with("<polyline") {
        let pts = points(&attr(line, "points").expect("points"));
        for w in pts.windows(2) {
          let mid =
            (f64::midpoint(w[0].0, w[1].0), f64::midpoint(w[0].1, w[1].1));
          pieces.push((mid, false));
        }
      } else if line.starts_with("<polygon") {
        let poly = points(&attr(line, "points").expect("points"));
        for (mid, covered) in &mut pieces {
          *covered |= inside(&poly, *mid);
        }
      }
    }
    (pieces.iter().filter(|(_, c)| *c).count(), pieces.len())
  }

  fn line_in_cylinder(radius: &str) -> String {
    svg(&format!(
      "Graphics3D[{{Red, Line[{{{{0, {radius}, 0.2}}, {{0, {radius}, 0.8}}}}], \
       White, Cylinder[{{{{0, 0, 0}}, {{0, 0, 1}}}}, 1]}}, \
       ViewPoint -> {{0.5, 3, 1}}, Boxed -> False]"
    ))
  }

  /// Regression: a line two hundredths inside the cylinder was painted
  /// over by the facets in front of it.
  #[test]
  fn line_just_inside_a_cylinder_stays_visible() {
    let s = line_in_cylinder("0.98");
    let (covered, total) = red_pieces_covered(&s);
    assert!(total > 0, "{s}");
    assert_eq!(covered, 0, "{s}");
  }

  #[test]
  fn line_deep_inside_a_cylinder_stays_hidden() {
    let s = line_in_cylinder("0.5");
    let (covered, total) = red_pieces_covered(&s);
    assert!(total > 0, "{s}");
    assert_eq!(covered, total, "{s}");
  }

  /// A profile curve along the edge of its surface of revolution, cut
  /// through by a disk it dips into, is drawn over both.
  #[test]
  fn profile_curve_through_a_disk_stays_visible() {
    let s = svg(
      "Graphics3D[{RevolutionPlot3D[{0, Sin[x], x}, {x, 0, Pi}, \
       {y, 0, 1}, Mesh -> None][[1]], \
       Red, Line[Table[{0, Sin[x], x}, {x, 0, Pi, Pi/90}]], \
       White, Cylinder[{{0, 0, 1.4}, {0, 0, 1.75}}, 1]}, \
       ViewPoint -> {2, 4, 2}, PlotRange -> {{-2, 2}, {-2, 2}, {0, 3.3}}, \
       Boxed -> False]",
    );
    let (covered, total) = red_pieces_covered(&s);
    assert!(total > 0, "{s}");
    assert_eq!(covered, 0, "{s}");
  }

  /// Regression: an outline edge shared with a face folded flat onto its
  /// own (both in one plane) counted as an edge hidden inside a solid, so
  /// the faces drawn after it in that plane painted over it. Wolfram's
  /// depth offset lifts it over every face of the plane.
  #[test]
  fn edge_between_faces_folded_flat_stays_visible() {
    let s = svg(
      "Graphics3D[{EdgeForm[Red], \
       Polygon[{{0, 0, 0}, {2, 0, 0}, {2, 2, 0}, {0, 2, 0}}], \
       EdgeForm[Black], \
       Polygon[{{2, 0, 0}, {2, 2, 0}, {1, 2, 0}, {1, 0, 0}}], \
       Polygon[{{3/2, -1, 0}, {3, -1, 0}, {3, 3, 0}, {3/2, 3, 0}}]}, \
       Boxed -> False]",
    );
    let (covered, total) = red_pieces_covered(&s);
    assert!(total > 0, "{s}");
    assert_eq!(covered, 0, "{s}");
  }

  /// Regression: the offset lifted a line a little inside a translucent
  /// solid over its front faces, so it showed at full strength instead of
  /// dimmed through them. The offset only applies against opaque faces.
  #[test]
  fn line_just_inside_a_translucent_cylinder_is_dimmed() {
    let s = svg(
      "Graphics3D[{Red, Line[{{0, 0.98, 0.2}, {0, 0.98, 0.8}}], \
       White, Opacity[0.8], Cylinder[{{0, 0, 0}, {0, 0, 1}}, 1]}, \
       ViewPoint -> {0.5, 3, 1}, Boxed -> False]",
    );
    let (covered, total) = red_pieces_covered(&s);
    assert!(total > 0, "{s}");
    assert_eq!(covered, total, "{s}");
  }

  /// Regression: a translucent line lifted over an opaque solid just in
  /// front of it was drawn across the solid. Only opaque lines are
  /// offset.
  #[test]
  fn translucent_line_just_behind_an_opaque_solid_stays_hidden() {
    let s = svg(
      "Graphics3D[{Red, Opacity[0.7], \
       Line[{{0, 0.98, 0.2}, {0, 0.98, 0.8}}], \
       White, Opacity[1], Cylinder[{{0, 0, 0}, {0, 0, 1}}, 1]}, \
       ViewPoint -> {0.5, 3, 1}, Boxed -> False]",
    );
    let (covered, total) = red_pieces_covered(&s);
    assert!(total > 0, "{s}");
    assert_eq!(covered, total, "{s}");
  }
}

mod vertex_colors {
  use super::*;

  /// The values of the `opacity` and `fill-opacity` attributes in `svg`.
  fn opacities(svg: &str) -> Vec<f64> {
    svg
      .split("opacity=\"")
      .skip(1)
      .filter_map(|rest| rest.split('"').next()?.parse().ok())
      .collect()
  }

  // `{r, g, b, a}` quadruples are RGBA colors: corners of differing alpha
  // make the face translucent, each fan triangle with the mean opacity of
  // its corners, rather than the colors being dropped.
  #[test]
  fn complex_vertex_colors_with_differing_alphas() {
    let s = svg(
      "Graphics3D[GraphicsComplex[{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, \
       {0, 1, 0}}, Polygon[{1, 2, 3, 4}], VertexColors -> {{1, 0, 0, 1}, \
       {1, 0, 0, 0.5}, {1, 0, 0, 0.2}, {1, 0, 0, 0}}]]",
    );
    let mut found = opacities(&s);
    found.sort_by(f64::total_cmp);
    let expected = [(1.0 + 0.2 + 0.0) / 3.0, (1.0 + 0.5 + 0.2) / 3.0];
    assert_eq!(found.len(), 2, "{s}");
    for (f, e) in found.iter().zip(expected) {
      assert!((f - e).abs() < 1e-9, "{found:?} vs {expected:?}");
    }
  }

  #[test]
  fn polygon_vertex_colors_with_rgbcolor_alphas() {
    let s = svg(
      "Graphics3D[Polygon[{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}}, \
       VertexColors -> {RGBColor[1, 0, 0, 1], RGBColor[0, 1, 0, 0.4], \
       RGBColor[0, 0, 1, 0.1]}]]",
    );
    let found = opacities(&s);
    assert_eq!(found.len(), 1, "{s}");
    assert!((found[0] - 0.5).abs() < 1e-9, "{found:?}");
  }

  // Opaque quadruples color the face like the triples do.
  #[test]
  fn opaque_rgba_quadruples_color_the_face() {
    let quads = svg(
      "Graphics3D[Polygon[{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}}, \
       VertexColors -> {{1, 0, 0, 1}, {1, 0, 0, 1}, {1, 0, 0, 1}}]]",
    );
    let triples = svg(
      "Graphics3D[Polygon[{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}}, \
       VertexColors -> {{1, 0, 0}, {1, 0, 0}, {1, 0, 0}}]]",
    );
    assert_eq!(quads, triples);
    assert!(opacities(&quads).is_empty(), "{quads}");
  }

  // The corner colors are blended across the face instead of the face
  // being drawn in one flat color.
  #[test]
  fn polygon_vertex_colors_blend_across_the_face() {
    let s = svg(
      "Graphics3D[Polygon[{{0, 0, 0}, {1, 0, 0}, {1, 1, 1}, {0, 1, 1}}, \
       VertexColors -> {Red, Green, Blue, Yellow}]]",
    );
    // Independent RGB directions require a two-dimensional color field.
    use base64::Engine;
    let colors: Vec<_> = s
      .split("data:image/png;base64,")
      .skip(1)
      .flat_map(|rest| {
        let bytes = base64::engine::general_purpose::STANDARD
          .decode(rest.split('"').next().unwrap())
          .unwrap();
        ::image::load_from_memory(&bytes)
          .unwrap()
          .to_rgb8()
          .pixels()
          .map(|p| (p[0], p[1], p[2]))
          .collect::<Vec<_>>()
      })
      .collect();
    assert!(!colors.is_empty(), "missing two-dimensional vertex colors");
    // Near the red corner the face is (lit) red: no green or blue.
    assert!(
      colors.iter().any(|&(r, g, b)| r > 150 && g < 60 && b < 60),
      "got: {colors:?}"
    );
  }

  #[test]
  fn line_vertex_colors_color_each_segment() {
    let s = svg(
      "Graphics3D[Line[{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}}, \
       VertexColors -> {Red, Red, Blue}]]",
    );
    assert!(s.contains("stroke=\"rgb(255,0,0)\""), "got: {s}");
    assert!(s.contains("stroke=\"rgb(128,0,128)\""), "got: {s}");
  }
}

mod list_contour_plot3d {
  use super::*;

  // `array[[i, j, k]]` sits at {k - 1, j - 1, i - 1}: the level 2.5 of a
  // field growing with the first index is the plane z = 1.5.
  #[test]
  fn data_index_order_and_origin() {
    clear_state();
    assert_eq!(
      interpret(
        "g = ListContourPlot3D[Table[x, {x, 1, 4}, {y, 1, 3}, {z, 1, 5}], \
         Contours -> {2.5}, Mesh -> None]; \
         {Head[g], Union[Round[Cases[g, GraphicsComplex[p_, ___] :> p, \
         Infinity][[1]][[All, 3]], 0.001]], MinMax[Cases[g, \
         GraphicsComplex[p_, ___] :> p, Infinity][[1]][[All, 1]]]}"
      )
      .unwrap(),
      "{Graphics3D, {1.5}, {0., 4.}}"
    );
  }

  #[test]
  fn draws_the_sphere_level() {
    let s = svg(
      "ListContourPlot3D[Table[x^2 + y^2 + z^2, {x, -1, 1, 0.25}, \
       {y, -1, 1, 0.25}, {z, -1, 1, 0.25}], Contours -> {0.5}, Mesh -> None]",
    );
    assert!(polygon_count(&s) > 100, "got: {s}");
    // Without a DataRange the box is fitted to the surface, whose ticks
    // run 2, 4, 6 (in sample-index units).
    assert!(s.contains(">6</text>"), "got: {s}");
  }

  #[test]
  fn data_range_spans_the_grid() {
    clear_state();
    assert_eq!(
      interpret(
        "g = ListContourPlot3D[Table[x, {x, 1, 4}, {y, 1, 3}, {z, 1, 5}], \
         Contours -> {2.5}, DataRange -> {{0, 1}, {0, 1}, {0, 1}}]; \
         Union[Round[Cases[g, GraphicsComplex[p_, ___] :> p, \
         Infinity][[1]][[All, 3]], 0.001]]"
      )
      .unwrap(),
      "{0.5}"
    );
  }
}

mod contour_plot3d {
  use super::*;

  #[test]
  fn default_box_ratios_are_a_cube() {
    clear_state();
    assert_eq!(
      interpret(
        "BoxRatios /. Options[ContourPlot3D[x^2 + y^2 + z^2 == 1, \
         {x, -1, 1}, {y, -1, 1}, {z, -1, 1}]]"
      )
      .unwrap(),
      "{1, 1, 1}"
    );
  }

  /// A compiled function taking the point as one vector argument
  /// (`cf[{x, y, z}]`) is sampled through its compiled body, and draws the
  /// same surface as the expression it computes.
  #[test]
  fn compiled_vector_argument_body() {
    let plot = |body: &str| {
      clear_state();
      interpret(&format!(
        "cf = Compile[{{{{p, _Real, 1}}, {{s, _Real}}}}, s p.p]; \
         ExportString[ContourPlot3D[{body}, {{x, -1, 1}}, {{y, -1, 1}}, \
         {{z, -1, 1}}, Contours -> {{0.5}}, Mesh -> None, PlotPoints -> 12], \
         \"SVG\"]"
      ))
      .unwrap()
    };
    assert_eq!(plot("cf[{x, y, z}, 1.]"), plot("x^2 + y^2 + z^2"));
    // Entries may be constants or expressions in the variables.
    assert_eq!(
      plot("cf[{x, 2 y, 0.5}, 2.]"),
      plot("2. (x^2 + 4 y^2 + 0.25)")
    );
  }

  /// A tube thinner than the sampling grid (here a torus whose minor
  /// radius is well below a grid step) is traced whole: the grid catches
  /// it at only a few samples, so the cells around it are subdivided before
  /// the surface is traced. Regression: only those few samples produced
  /// triangles, so the ring came out as a dashed line of specks with wide
  /// gaps between them.
  #[test]
  fn tube_thinner_than_the_grid_is_traced_whole() {
    // The largest angular gap between the ring's vertices around its axis
    // and the largest distance of a vertex from the ring's center line.
    let ring = |plane: &str, center: &str, ranges: &str, points: u32| {
      clear_state();
      interpret(&format!(
        "pts = First[Cases[ContourPlot3D[\
           ({plane} - 1)^2 + ({center})^2 == 0.03^2, {ranges}, \
           Mesh -> None, PlotPoints -> {points}], \
           GraphicsComplex[p_, ___] :> p, Infinity]]; \
         {{Max[Differences[Sort[ArcTan @@@ pts[[All, {{1, 3}}]]]]], \
           Max[Abs[Sqrt[pts[[All, 1]]^2 + pts[[All, 3]]^2] - 1]]}}"
      ))
      .unwrap()
    };
    let check = |result: String| {
      let values: Vec<f64> = result
        .trim_matches(|c| c == '{' || c == '}')
        .split(", ")
        .map(|v| v.parse().unwrap())
        .collect();
      assert!(values[0] < 0.05, "the ring has a gap: {result}");
      assert!(values[1] < 0.05, "a vertex strays off the ring: {result}");
    };
    // A ring in the x-z plane, at a y that falls between grid planes.
    check(ring(
      "Sqrt[x^2 + z^2]",
      "y - 0.1",
      "{x, -1.2, 1.2}, {y, -0.7, 0.9}, {z, -1.2, 1.2}",
      30,
    ));
    // The same ring on a grid plane, sampled more coarsely across it.
    check(ring(
      "Sqrt[x^2 + z^2]",
      "y",
      "{x, -1.2, 1.2}, {y, -3, 1.2}, {z, -3, 1.2}",
      50,
    ));
  }

  /// `ColorFunction` colors each facet by `f[x, y, z, value]` with every
  /// argument scaled to 0..1, so a function of the scaled height paints
  /// the lower and upper half of a sphere differently. A named gradient
  /// colors by height too.
  #[test]
  fn color_function() {
    let sphere = "ContourPlot3D[x^2 + y^2 + z^2, {x, -1, 1}, {y, -1, 1}, \
                  {z, -1, 1}, Contours -> {0.8}, Mesh -> None";
    let reddish = |c: &String| {
      let v: Vec<u16> = c
        .split(',')
        .map(|x| x.trim().parse::<u16>().unwrap())
        .collect();
      v[0] > v[1] + 60 && v[0] > v[2] + 60
    };
    let bluish = |c: &String| {
      let v: Vec<u16> = c
        .split(',')
        .map(|x| x.trim().parse::<u16>().unwrap())
        .collect();
      v[2] > v[0] + 60 && v[2] > v[1] + 60
    };
    let halves = fills(&svg(&format!(
      "{sphere}, ColorFunction -> Function[{{x, y, z, f}}, \
       If[z > 0.5, Red, Blue]]]"
    )));
    assert!(halves.iter().any(reddish), "{halves:?}");
    assert!(halves.iter().any(bluish), "{halves:?}");
    // The value argument is passed too: one level gives one color.
    let by_value = fills(&svg(&format!(
      "{sphere}, ColorFunction -> Function[{{x, y, z, f}}, \
       If[f >= 0, Blue, Red]]]"
    )));
    assert!(by_value.iter().any(bluish) && !by_value.iter().any(reddish));
    let plain = fills(&svg(&format!("{sphere}]")));
    let rainbow =
      fills(&svg(&format!("{sphere}, ColorFunction -> \"Rainbow\"]")));
    assert!(!plain.iter().any(bluish));
    assert!(rainbow.iter().any(bluish) && rainbow.iter().any(reddish));
  }

  /// While the plot looks at its body with the variables still free, a
  /// compiled function given those variables in a vector stays
  /// unevaluated, instead of iterating its `FixedPoint` symbolically
  /// without end.
  #[test]
  fn compiled_vector_argument_iteration_is_not_run_symbolically() {
    clear_state();
    assert_eq!(
      interpret(
        "cf = Compile[{{p, _Real, 1}}, FixedPoint[(# + p.p/#)/2 &, 1., \
         SameTest -> (Abs[#1 - #2] < 10^-6 &)]]; \
         Head[ContourPlot3D[cf[{x, y, z}], {x, -1, 1}, {y, -1, 1}, \
         {z, -1, 1}, Contours -> {0.5}, PlotPoints -> 8]]"
      )
      .unwrap(),
      "Graphics3D"
    );
  }
}

mod stream_plot3d {
  use super::*;

  #[test]
  fn draws_colored_streamlines() {
    clear_state();
    assert_eq!(
      interpret(
        "g = StreamPlot3D[{-y, x, 0.2}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, \
         StreamPoints -> 10]; {Head[g], Length[Cases[g, _Line, Infinity]], \
         FreeQ[Cases[g, _Line, Infinity], Line[_]]}"
      )
      .unwrap(),
      "{Graphics3D, 10, True}"
    );
  }

  // The lattice seeds sit 10% inside the box, as in wolframscript.
  #[test]
  fn corner_seed_lies_on_its_streamline() {
    clear_state();
    assert_eq!(
      interpret(
        "g = StreamPlot3D[{-y, x, 0.2}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, \
         StreamPoints -> 8]; Min[Norm[# - {-0.8, -0.8, -0.8}] & /@ \
         Flatten[Cases[g, Line[p_, ___] :> p, Infinity], 1]] < 10^-9"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn renders_svg() {
    let s = svg(
      "StreamPlot3D[{-y, x, 0.2}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, \
       StreamPoints -> 10]",
    );
    assert!(s.matches("<line").count() > 100, "got: {s}");
  }
}

/// The `width`/`height` the root `<svg>` element declares.
fn size(svg: &str) -> (f64, f64) {
  let header = &svg[..svg.find('>').unwrap()];
  let attr = |name: &str| -> f64 {
    let key = format!(" {name}=\"");
    let rest = &header[header.find(&key).unwrap() + key.len()..];
    rest[..rest.find('"').unwrap()].parse().unwrap()
  };
  (attr("width"), attr("height"))
}

mod framing {
  use super::*;

  /// Regression: an unboxed, elongated scene seen head-on down a coordinate
  /// axis (`ViewPoint -> Front`) in a picture of fixed size fits its box
  /// outline to the frame, as Wolfram does, instead of fitting the sphere
  /// around the box into the picture's narrow side. A tall column then
  /// runs over nearly the picture's whole height.
  #[test]
  fn elongated_head_on_view_fits_its_outline() {
    let s = svg(
      "Graphics3D[Cuboid[{-4, -3, -3}, {10, 0, 40}], Boxed -> False, \
       ViewPoint -> Front, ImageSize -> {300, 450}]",
    );
    assert_eq!(size(&s), (300.0, 450.0));
    let ys: Vec<f64> = s
      .split("<polygon points=\"")
      .skip(1)
      .flat_map(|poly| {
        let pts = poly.split('"').next().unwrap();
        pts
          .split(' ')
          .filter_map(|pt| pt.split(',').nth(1)?.parse::<f64>().ok())
          .collect::<Vec<_>>()
      })
      .collect();
    assert!(!ys.is_empty(), "{s}");
    let lo = ys.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // Sphere framing drew it about 285 px tall.
    assert!(hi - lo > 400.0, "{lo}..{hi}\n{s}");
  }

  /// `AspectRatio -> Full` stretches the scene to the width and height
  /// `ImageSize` gives it, whatever the box's own proportions.
  #[test]
  fn aspect_ratio_full_fills_the_image_size() {
    let s = svg(
      "Graphics3D[{EdgeForm[Black], Cuboid[{-2, -2, 0}, {2, 2, 1}]}, \
       Boxed -> False, ViewPoint -> {0, -100, 0}, ImageSize -> {250, 350}, \
       AspectRatio -> Full, PlotRange -> {{-2, 2}, All, {0, 1}}]",
    );
    assert_eq!(size(&s), (250.0, 350.0));
    let ys: Vec<f64> = s
      .split(" y1=\"")
      .skip(1)
      .chain(s.split(" y2=\"").skip(1))
      .filter_map(|r| r.split('"').next()?.parse().ok())
      .collect();
    let lo = ys.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // The unit-high slab fills nearly the whole height, not a quarter.
    assert!(hi - lo > 300.0, "{lo}..{hi}\n{s}");
  }

  /// Regression: `ImageSize -> {w, h}` with an explicit `AspectRatio` of a
  /// different shape grew the picture to `w × (w r)`. The picture keeps the
  /// requested size and the scene, at ratio `r`, is centered inside it.
  #[test]
  fn explicit_image_size_letterboxes_a_different_aspect_ratio() {
    let wide = svg(
      "Graphics3D[Sphere[], ImageSize -> {500, 300}, AspectRatio -> 1, \
       Background -> Black]",
    );
    assert_eq!(size(&wide), (500.0, 300.0));
    // The whole frame takes the scene's background.
    assert!(
      wide.contains("<rect width=\"500\" height=\"300\" fill=\"rgb(0,0,0)\"/>"),
      "{wide}"
    );
    // The square scene sits in the middle, as tall as the picture.
    assert!(
      wide.contains("<svg x=\"100\" y=\"0\" width=\"300\" height=\"300\""),
      "{wide}"
    );

    let tall =
      svg("Graphics3D[Sphere[], ImageSize -> {200, 400}, AspectRatio -> 1/2]");
    assert_eq!(size(&tall), (200.0, 400.0));
    assert!(
      tall.contains("<svg x=\"0\" y=\"150\" width=\"200\" height=\"100\""),
      "{tall}"
    );

    // `Show` adds the size to a scene that carries its own `AspectRatio`.
    let shown = svg(
      "Show[Graphics3D[Sphere[], AspectRatio -> 1], ImageSize -> {500, 300}]",
    );
    assert_eq!(size(&shown), (500.0, 300.0));

    // A matching shape is drawn directly, without a frame.
    let matching =
      svg("Graphics3D[Sphere[], ImageSize -> {300, 300}, AspectRatio -> 1]");
    assert_eq!(size(&matching), (300.0, 300.0));
    assert_eq!(matching.matches("<svg").count(), 1, "{matching}");
  }

  /// Regression: the letterboxed picture keeps the `ImageSize` it was
  /// given in its symbolic form.
  #[test]
  fn letterboxed_graphics3d_keeps_its_image_size_option() {
    clear_state();
    assert_eq!(
      interpret(
        "Options[Graphics3D[Sphere[], ImageSize -> {500, 300}, \
         AspectRatio -> 1], ImageSize]"
      )
      .unwrap(),
      "{ImageSize -> {500, 300}}"
    );
  }

  /// The y range of the drawn `<polygon>` vertices in an SVG.
  fn polygon_y_extent(svg: &str) -> (f64, f64) {
    svg
      .split("<polygon points=\"")
      .skip(1)
      .filter_map(|rest| rest.split('"').next())
      .flat_map(|points| points.split_whitespace())
      .filter_map(|pair| pair.split(',').nth(1)?.parse::<f64>().ok())
      .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), y| {
        (lo.min(y), hi.max(y))
      })
  }

  /// Regression: an unboxed scene seen from an explicit `ViewPoint` at a
  /// fixed `ImageSize` was sphere-framed even with an explicit
  /// `AspectRatio`, so the projected box was not stretched to the picture
  /// and a squat box stayed a sliver.
  #[test]
  fn explicit_aspect_ratio_stretches_an_unboxed_aimed_scene() {
    let scene = "Graphics3D[Polygon[{{4, 0, 0}, {0, 4, 0}, {0, 0, 4}}], \
       Boxed -> False, ViewPoint -> {2, 1, .5}, BoxRatios -> {1, 1, 0.4}, \
       ImageSize -> {300, 300}";
    let (lo, hi) = polygon_y_extent(&svg(&format!("{scene}]")));
    let plain = hi - lo;
    let s = svg(&format!("{scene}, AspectRatio -> 1]"));
    assert_eq!(size(&s), (300.0, 300.0));
    let (lo, hi) = polygon_y_extent(&s);
    assert!(hi - lo > 1.8 * plain, "{plain} -> {}\n{s}", hi - lo);
  }

  /// Regression: `Plot3D` ignored an explicit `AspectRatio`: the picture
  /// took the requested shape, but the surface was not stretched to it.
  #[test]
  fn explicit_aspect_ratio_stretches_plot3d() {
    let plot = "Plot3D[4 - x - y, {x, 0, 4}, {y, 0, 4}, Mesh -> None, \
       Axes -> False, Boxed -> False, ImageSize -> 300";
    let plain = svg(&format!("{plot}]"));
    let (lo, hi) = polygon_y_extent(&plain);
    let plain_span = hi - lo;
    let plain_height = size(&plain).1;
    let s = svg(&format!("{plot}, AspectRatio -> 1]"));
    assert_eq!(size(&s), (300.0, 300.0));
    let (lo, hi) = polygon_y_extent(&s);
    // The surface grows with the picture's height.
    let expected = plain_span * 300.0 / plain_height;
    assert!(
      (hi - lo - expected).abs() < 0.05 * expected,
      "{} vs {expected}\n{s}",
      hi - lo
    );
  }

  /// Regression: an explicit `AspectRatio` stretched a scene whose box is
  /// drawn, so a tall body and a flat one both filled a square picture.
  /// The box keeps the data's proportions; only `Boxed -> False` scenes are
  /// stretched to the picture's shape.
  #[test]
  fn explicit_aspect_ratio_keeps_the_proportions_of_a_boxed_scene() {
    let shape = |code: &str| {
      let s = svg(code);
      let (x0, x1, y0, y1) = s
        .split("<polygon points=\"")
        .skip(1)
        .filter_map(|rest| rest.split('"').next())
        .flat_map(str::split_whitespace)
        .filter_map(|pair| {
          let (x, y) = pair.split_once(',')?;
          Some((x.parse::<f64>().ok()?, y.parse::<f64>().ok()?))
        })
        .fold(
          (f64::MAX, f64::MIN, f64::MAX, f64::MIN),
          |(x0, x1, y0, y1), (x, y)| {
            (x0.min(x), x1.max(x), y0.min(y), y1.max(y))
          },
        );
      ((y1 - y0) / (x1 - x0), size(&s))
    };
    for plot in [
      // Tall and narrow, then wide and flat.
      "SphericalPlot3D[1 + 3 Cos[t]^2, {t, 0, Pi}, {p, 0, 2 Pi}, \
       PlotPoints -> 12",
      "SphericalPlot3D[1 + 3 Sin[t]^2, {t, 0, Pi}, {p, 0, 2 Pi}, \
       PlotPoints -> 12",
      "Graphics3D[Cuboid[{0, 0, 0}, {1, 1, 4}]",
      "Graphics3D[Cuboid[{0, 0, 0}, {4, 4, 1}]",
      "Plot3D[x y, {x, 0, 1}, {y, 0, 1}, Mesh -> None, PlotPoints -> 8",
    ] {
      let (natural, _) = shape(&format!("{plot}, Axes -> False]"));
      for ratio in [0.5, 1.0, 1.5] {
        let height = 300.0 * ratio;
        for image_size in ["300".to_string(), format!("{{300, {height}}}")] {
          let options = format!(
            "Axes -> False, AspectRatio -> {ratio}, ImageSize -> {image_size}"
          );
          let (boxed, picture) = shape(&format!("{plot}, {options}]"));
          assert_eq!(picture, (300.0, height), "{plot} {options}");
          assert!(
            (boxed / natural - 1.0).abs() < 0.03,
            "{plot} {options}: {natural} became {boxed}"
          );
          // Without the box the same scene takes the picture's shape.
          let (unboxed, _) =
            shape(&format!("{plot}, Boxed -> False, {options}]"));
          assert!(
            (unboxed / boxed - 1.0).abs() > 0.05,
            "{plot} {options}: unboxed scene kept {boxed}"
          );
        }
      }
    }
  }

  /// Regression: a surface plot given an `AspectRatio` drew a square
  /// picture whatever the ratio, even for `AspectRatio -> Automatic`.
  #[test]
  fn aspect_ratio_sets_the_height_of_surface_plots() {
    for plot in [
      "Plot3D[x y, {x, 0, 1}, {y, 0, 1}, PlotPoints -> 8",
      "ListPlot3D[{{1, 2}, {3, 5}}",
      "ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 1}, PlotPoints -> 8",
      "RevolutionPlot3D[t^2, {t, 0, 1}, PlotPoints -> 8",
      "ContourPlot3D[x + y + z, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}, \
       PlotPoints -> 6",
    ] {
      let picture = |options: &str| {
        size(&svg(&format!("{plot}, ImageSize -> 300{options}]")))
      };
      for (ratio, height) in [("1/2", 150.0), ("1", 300.0), ("3/2", 450.0)] {
        assert_eq!(
          picture(&format!(", AspectRatio -> {ratio}")),
          (300.0, height),
          "{plot} {ratio}"
        );
      }
      assert_eq!(picture(", AspectRatio -> Automatic"), picture(""), "{plot}");
    }
  }

  /// Regression: with an explicit `AspectRatio` the tick labels' reach was
  /// measured at the unstretched scale, so a box stretched taller than its
  /// natural shape pushed the labels at its top and bottom corners past
  /// the picture's edges, where they were cut off.
  #[test]
  fn stretched_box_keeps_its_tick_labels_inside_the_picture() {
    for ratio in ["1", "1.2", "3/2"] {
      let s = svg(&format!(
        "Graphics3D[Arrow[{{{{0, 0, 0}}, {{5, 5, 0}}}}], Axes -> True, \
         Boxed -> False, \
         PlotRange -> {{{{-10, 10}}, {{-10, 10}}, {{-5, 10}}}}, \
         AspectRatio -> {ratio}]"
      ));
      let (_, height) = size(&s);
      let ys: Vec<f64> = s
        .split("<text ")
        .skip(1)
        .filter_map(|t| t.split("y=\"").nth(1)?.split('"').next())
        .filter_map(|v| v.parse::<f64>().ok())
        .collect();
      assert!(ys.len() > 10, "{ratio}: {s}");
      // A 10-point label centered on its `y` reaches about 5 px each way.
      for y in ys {
        assert!(
          (5.0..=height - 5.0).contains(&y),
          "{ratio}: label at y = {y} in a {height} px picture"
        );
      }
    }
  }

  /// The x range of the drawn `<line>` endpoints in an SVG.
  fn line_x_extent(svg: &str) -> (f64, f64) {
    let mut xs = Vec::new();
    for line in svg.lines().filter(|l| l.starts_with("<line ")) {
      for key in ["x1=\"", "x2=\""] {
        if let Some(rest) = line.split(key).nth(1)
          && let Some(v) = rest.split('"').next()
          && let Ok(x) = v.parse::<f64>()
        {
          xs.push(x);
        }
      }
    }
    xs.iter()
      .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| {
        (lo.min(x), hi.max(x))
      })
  }

  // `PlotRangePadding` widens the displayed box around an explicit
  // `PlotRange`; a negative padding narrows it and zooms in. Seen from
  // straight above, a square of half-width 7 in a range of half-width 10
  // spans 7/(10 + p) of the picture's half-width.
  #[test]
  fn plot_range_padding_scales_the_framing() {
    let span = |pad: &str| {
      let s = svg(&format!(
        "Graphics3D[{{EdgeForm[Black], FaceForm[None], \
         Cuboid[{{-7, -7, 0}}, {{7, 7, 1}}]}}, \
         PlotRange -> {{{{-10, 10}}, {{-10, 10}}, {{0, 2}}}}, \
         Boxed -> False, ViewPoint -> {{0, 0, 100}}, ImageSize -> 400, \
         PlotRangePadding -> {pad}]"
      ));
      let (lo, hi) = line_x_extent(&s);
      (hi - lo) / 400.0
    };
    let close = |a: f64, b: f64| (a - b).abs() < 0.01;
    assert!(close(span("None"), 0.7), "{}", span("None"));
    assert!(close(span("-2"), 7.0 / 8.0), "{}", span("-2"));
    assert!(close(span("2"), 7.0 / 12.0), "{}", span("2"));
    // `Scaled[0.1]` is a tenth of the *padded* width: 20 / 0.8 = 25
    // across (wolframscript's `AbsoluteOptions` of a unit `Cuboid[]` under
    // `PlotRangePadding -> Scaled[0.1]` reports a padding of 0.125).
    assert!(
      close(span("Scaled[0.1]"), 7.0 / 12.5),
      "{}",
      span("Scaled[0.1]")
    );
    assert!(
      close(span("{{2, 2}, 0, 0}"), 14.0 / 24.0),
      "{}",
      span("{{2, 2}, 0, 0}")
    );
  }

  // An absolute `PlotRangePadding` is a length in plot coordinates even
  // when `BoxRatios` reshapes the box, and the ratios are those of the
  // padded box: the square still spans 7/12 of the picture, where padding
  // the rescaled coordinates by 2 shrank it to 7/30.
  #[test]
  fn plot_range_padding_is_in_plot_coordinates_under_box_ratios() {
    let span = |extra: &str| {
      let s = svg(&format!(
        "Graphics3D[{{EdgeForm[Black], FaceForm[None], \
         Cuboid[{{-7, -7, 0}}, {{7, 7, 1}}]}}, \
         PlotRange -> {{{{-10, 10}}, {{-10, 10}}, {{0, 2}}}}, \
         Boxed -> False, ViewPoint -> {{0, 0, 100}}, ImageSize -> 400, \
         PlotRangePadding -> 2{extra}]"
      ));
      let (lo, hi) = line_x_extent(&s);
      (hi - lo) / 400.0
    };
    let close = |a: f64, b: f64| (a - b).abs() < 0.01;
    for ratios in [", BoxRatios -> {1, 1, 1}", ", BoxRatios -> {1, 1, 0.4}"] {
      assert!(
        close(span(ratios), 7.0 / 12.0),
        "{ratios}: {}",
        span(ratios)
      );
    }
  }

  // `Show` of a `Plot3D` (which carries `BoxRatios -> {1, 1, 0.4}`) under
  // an absolute `PlotRangePadding` widens each axis by that many units, not
  // by that many units of the rescaled box: no ticks far outside the range.
  #[test]
  fn show_plot3d_with_absolute_padding_keeps_the_axis_ranges() {
    let s = svg(
      "Show[Plot3D[x, {x, 0, 100}, {y, 0, 10}], \
       PlotRange -> {{0, 100}, {0, 10}, {0, 180}}, \
       PlotRangePadding -> {10, 1, 0}, Boxed -> False]",
    );
    for bad in [">-100<", ">200<", ">-50<"] {
      assert!(!s.contains(bad), "unexpected tick {bad}");
    }
    for good in [">50<", ">100<", ">150<", ">5<", ">10<"] {
      assert!(s.contains(good), "missing tick {good}");
    }
  }

  // wolframscript draws the unit cube 360 x 391: the height follows the
  // box projected in perspective from the default ViewPoint.
  #[test]
  fn picture_height_follows_the_projected_box() {
    let (w, h) = size(&svg("Graphics3D[Cuboid[]]"));
    assert_eq!(w, 360.0);
    assert!((384.0..=395.0).contains(&h), "height {h}");
    // A flat wide box gives a wide picture (wolframscript: 360 x 237 for
    // this ellipsoid).
    let (_, h) = size(&svg("Graphics3D[Ellipsoid[{0, 0, 0}, {2, 1, 0.5}]]"));
    assert!((225.0..=250.0).contains(&h), "height {h}");
    // Plot3D's 1 x 1 x 0.4 box with its tick labels (wolframscript 290.7;
    // Woxi's labels sit a little closer to the box).
    let (_, h) = size(&svg("Plot3D[Sin[x] Cos[y], {x, -3, 3}, {y, -3, 3}]"));
    assert!((265.0..=295.0).contains(&h), "height {h}");
  }

  #[test]
  fn explicit_image_size_pair_keeps_its_height() {
    assert_eq!(
      size(&svg("Graphics3D[Cuboid[], ImageSize -> {300, 200}]")),
      (300.0, 200.0)
    );
  }

  // In perspective the cube's near vertical edge is drawn longer than the
  // far ones; orthographically (a ViewPoint at infinity) they are equal.
  #[test]
  fn default_view_is_perspective() {
    let pic = |vp: &str| {
      svg(&format!(
        "Graphics3D[{{EdgeForm[], Cuboid[]}}, ViewPoint -> {vp}, \
         Boxed -> False]"
      ))
    };
    assert_ne!(pic("{1.3, -2.4, 2}"), pic("{1.3, -2.4, 2} Infinity"));
  }

  // `ViewPoint -> Top` is the finite `Above` (wolframscript draws the
  // box's far side inset), not an orthographic view.
  #[test]
  fn top_is_above() {
    let pic =
      |vp: &str| svg(&format!("Graphics3D[Cuboid[], ViewPoint -> {vp}]"));
    assert_eq!(pic("Top"), pic("Above"));
    assert_eq!(pic("Bottom"), pic("Below"));
  }

  // A cone's base is a disk: its box is 2 x 2 x 2 (a cube), not stretched
  // by the radius along the axis.
  #[test]
  fn cone_bounds_are_its_disk_and_apex() {
    assert_eq!(
      size(&svg("Graphics3D[Cone[{{0, 0, 0}, {0, 0, 2}}, 1]]")),
      size(&svg(
        "Graphics3D[{Opacity[0], Cuboid[{-1, -1, 0}, {1, 1, 2}]}]"
      ))
    );
  }

  // An axis the contents do not extend along gets the range Wolfram gives
  // it: {0, 2c} at c, {-1, 1} at 0.
  #[test]
  fn flat_scene_gets_depth() {
    assert_eq!(
      size(&svg(
        "Graphics3D[Polygon[{{0, 0, 5}, {10, 0, 5}, {10, 10, 5}}]]"
      )),
      size(&svg(
        "Graphics3D[{Polygon[{{0, 0, 5}, {10, 0, 5}, {10, 10, 5}}], \
         Point[{0, 0, 0}], Point[{0, 0, 10}]}]"
      ))
    );
  }
}

mod plot_range_clipping {
  use super::*;

  /// A `Plot3D` cut off by its vertical `PlotRange` keeps its clipping
  /// caps when shown together with other 3D graphics: the surface is cut
  /// at the range and the parts beyond lie flat on its ends in the
  /// `ClippingStyle` (light gray by default), as in the standalone plot.
  /// The symbolic form used to clamp the samples to the range instead,
  /// so `Show` drew the cut parts as flat terraces colored like the
  /// surface, with a jagged rim along the sampling grid.
  #[test]
  fn shown_surface_keeps_its_clipping_caps() {
    let shown = |options: &str| {
      svg(&format!(
        "Show[Plot3D[x^3 - 3 x y^2, {{x, -2, 2}}, {{y, -2, 2}}, \
         PlotRange -> {{-2, 2}}, ColorFunction -> \"BlueGreenYellow\"{options}], \
         Graphics3D[{{Red, Polygon[{{{{-2, 0, -2}}, {{2, 0, -2}}, {{2, 0, 2}}}}]}}]]"
      ))
    };
    let gray = "204,204,204".to_string();
    assert!(fills(&shown("")).contains(&gray));
    assert!(!fills(&shown(", ClippingStyle -> None")).contains(&gray));
    // The cut parts become caps, not surface colored by `ColorFunction`:
    // without them fewer polygons are drawn.
    assert!(
      polygon_count(&shown(""))
        > polygon_count(&shown(", ClippingStyle -> None"))
    );
    let blue = svg(
      "Show[Plot3D[x^3 - 3 x y^2, {x, -2, 2}, {y, -2, 2}, \
       PlotRange -> {-2, 2}, ClippingStyle -> Blue], \
       Graphics3D[Sphere[{0, 0, 0}, 0.1]]]",
    );
    assert!(!fills(&blue).contains(&gray));
  }

  /// Labels are cut off at the box the scene displays: `Show` inheriting
  /// the range of a `ParametricPlot3D` keeps labels set just off the
  /// surface inside the range's padding and drops those beyond it, as in
  /// Wolfram's snapshot of a torus with labeled points. Without padding
  /// every label past the bare range is dropped.
  #[test]
  fn text_is_cut_off_by_the_padded_box() {
    let labels = |options: &str| {
      let s = svg(&format!(
        "Show[{{ParametricPlot3D[{{(3 + Cos[v]) Cos[u], (3 + Cos[v]) Sin[u], \
         Sin[v]}}, {{u, 0, 2 Pi}}, {{v, 0, 2 Pi}}{options}], \
         Graphics3D[{{Text[\"Qa\", {{4.2, 0, 0}}], Text[\"Qb\", {{0, 0, 1.08}}], \
         Text[\"Qc\", {{0, 0, 1.3}}], Text[\"Qd\", {{4.5, 0, 0}}]}}]}}]"
      ));
      ["Qa", "Qb", "Qc", "Qd"].map(|l| s.contains(&format!(">{l}<")))
    };
    assert_eq!(labels(""), [true, true, false, false]);
    assert_eq!(
      labels(", PlotRangePadding -> None"),
      [false, false, false, false]
    );
  }

  /// An axis given an interval of no extent (`{0, 0}`) is framed by the
  /// contents, while the other axes keep their explicit intervals. The
  /// whole `PlotRange` used to be dropped, so every scene filled its
  /// frame regardless of the fixed ranges.
  #[test]
  fn an_axis_interval_without_extent_is_automatic() {
    let scene = |range: &str| {
      svg(&format!(
        "Graphics3D[Cylinder[{{{{0, 0, 0}}, {{0, 1, 0}}}}, 2], \
         PlotRange -> {range}]"
      ))
    };
    assert_eq!(
      scene("{{-5, 5}, {0, 0}, {-5, 5}}"),
      scene("{{-5, 5}, Automatic, {-5, 5}}")
    );
    assert_ne!(
      scene("{{-5, 5}, {0, 0}, {-5, 5}}"),
      scene("Automatic"),
      "the explicit intervals of the other axes must still frame the scene"
    );
    // A reversed interval spans what the ordered one does.
    assert_eq!(
      scene("{{-5, 5}, {1, 0}, {-5, 5}}"),
      scene("{{-5, 5}, {0, 1}, {-5, 5}}")
    );
  }

  // `PlotRange -> {…, {0, 1}}` cuts the unit sphere down to its upper
  // half instead of letting it spill below the box.
  #[test]
  fn sphere_is_cut_to_the_range() {
    // Seen from the front, the picture is framed by the box; the cut-away
    // lower half would reach far below it.
    let half = svg(
      "Graphics3D[Sphere[], PlotRange -> {{-1, 1}, {-1, 1}, {0, 1}}, \
       ViewPoint -> Front]",
    );
    assert!(polygon_count(&half) > 50, "{half}");
    let (_, height) = size(&half);
    for poly in half.split("<polygon points=\"").skip(1) {
      let pts = poly.split('"').next().unwrap();
      for pt in pts.split(' ') {
        let y: f64 = pt.split(',').nth(1).unwrap().parse().unwrap();
        assert!(y <= height + 1.0, "spills below the box: {y}");
      }
    }
  }

  // A list of symbolic view points names the corner between them: each
  // direction sets its own coordinate (`{Left, Top}` is `{-2, 0, 2}`),
  // instead of falling back to the default view point.
  #[test]
  fn symbolic_view_point_list_names_a_corner() {
    let scene = |vp: &str| {
      svg(&format!(
        "Graphics3D[{{Cuboid[{{0, 0, 0}}, {{3, 1, 1}}], \
         Cuboid[{{2, 1, 0}}, {{3, 4, 2}}]}}, ViewPoint -> {vp}]"
      ))
    };
    for (symbolic, numeric) in [
      ("{Left, Top}", "{-2, 0, 2}"),
      ("{Right, Top}", "{2, 0, 2}"),
      ("{Front, Below}", "{0, -2, -2}"),
      ("{Top, Left, Front}", "{-2, -2, 2}"),
      ("{Back, Right, Bottom}", "{2, 2, -2}"),
    ] {
      let drawn = scene(symbolic);
      assert_eq!(drawn, scene(numeric), "{symbolic}");
      assert_ne!(drawn, scene("{1.3, -2.4, 2}"), "{symbolic}");
    }
    assert_ne!(scene("{Left, Top}"), scene("{Right, Top}"));
  }

  // `Style[…, Bold, Italic]` on a 3D label reaches the drawn text, as it
  // does in 2D graphics (the slant and weight were dropped).
  #[test]
  fn styled_label_keeps_slant_and_weight() {
    for code in [
      "Graphics3D[{Inset[Text[Style[\"lbl\", 15, Italic, Bold, Red]], {0, 0, 0}]}]",
      "Graphics3D[{Text[Style[\"lbl\", Italic, Bold], {0, 0, 0}]}]",
    ] {
      let out = svg(code);
      let tag = out
        .split("<text ")
        .find(|t| t.contains(">lbl<"))
        .unwrap_or_else(|| panic!("no label: {out}"));
      assert!(tag.contains("font-style=\"italic\""), "{tag}");
      assert!(tag.contains("font-weight=\"bold\""), "{tag}");
    }
    let plain = svg("Graphics3D[{Text[\"lbl\", {0, 0, 0}]}]");
    assert!(!plain.contains("font-style=\"italic\""), "{plain}");
  }

  // A rational label is typeset as a stacked fraction in 3D, as it is in
  // 2D graphics: numerator and denominator on their own lines with a bar
  // between them, not `1/30` written on one line.
  #[test]
  fn rational_label_is_a_stacked_fraction() {
    for code in [
      "Graphics3D[{Text[1/30, {0, 0, 0}]}]",
      "Graphics3D[{Text[-7/4, {1, 2, 3}]}, Boxed -> False]",
    ] {
      let out = svg(code);
      assert!(!out.contains("/30<") && !out.contains("/4<"), "{out}");
      let texts: Vec<&str> = out
        .split("<text ")
        .skip(1)
        .map(|t| t.split('>').nth(1).unwrap_or("").split('<').next().unwrap())
        .collect();
      let (num, den) = if code.contains("1/30") {
        ("1", "30")
      } else {
        // A negative fraction sets its minus sign before the bar.
        assert!(texts.contains(&"\u{2212}"), "no minus: {texts:?}");
        ("7", "4")
      };
      assert!(texts.contains(&num) && texts.contains(&den), "{texts:?}");
      assert!(out.contains("<line "), "no fraction bar: {out}");
    }
  }

  // `Background -> color` paints a panel behind a 3D label, whether it is
  // the `Text`'s own option or a directive of a `Style` around the `Text`.
  #[test]
  fn label_background_paints_a_panel() {
    for code in [
      "Graphics3D[{Style[Text[1/2, {0, 0, 0}], 12, Background -> Yellow]}]",
      "Graphics3D[{Text[\"lbl\", {0, 0, 0}, Background -> Yellow]}]",
      "Graphics3D[{Text[Style[\"lbl\", 14], {0, 0, 0}, {0, 0}, \
       Background -> Yellow]}]",
    ] {
      let out = svg(code);
      let rect = out
        .find("fill=\"rgb(255,255,0)\"")
        .unwrap_or_else(|| panic!("no panel for {code}: {out}"));
      // The panel is drawn under the label, not over it.
      let text = out.rfind("<text ").unwrap();
      assert!(rect < text, "panel drawn over the label: {out}");
    }
    // The label's own option overrides the `Style` around it, and
    // `Background -> None` draws no panel.
    let own = svg(
      "Graphics3D[{Style[Text[\"a\", {0, 0, 0}, Background -> Red], \
       Background -> Yellow]}]",
    );
    assert!(own.contains("fill=\"rgb(255,0,0)\""), "{own}");
    assert!(!own.contains("fill=\"rgb(255,255,0)\""), "{own}");
    let none = svg(
      "Graphics3D[{Style[Text[\"a\", {0, 0, 0}, Background -> None], \
       Background -> Yellow]}]",
    );
    assert!(!none.contains("fill=\"rgb(255,255,0)\""), "{none}");
    let plain = svg("Graphics3D[{Text[\"a\", {0, 0, 0}]}]");
    assert!(!plain.contains("<rect x="), "{plain}");
  }

  // A `Style[…, Background -> c]` that is the label itself (inside the
  // `Text`) shades the label's box too, as it does in a 2D `Text`, and it
  // wins over the `Text`'s own `Background`.
  #[test]
  fn label_style_background_paints_a_panel() {
    for code in [
      "Graphics3D[{Text[Style[\"lbl\", 20, Red, Bold, Background -> Yellow], \
       {0, 0, 0}]}]",
      "Graphics3D[{Text[Style[Row[{\"a \", 2}], Background -> Yellow], \
       {1, 2, 3}]}]",
      "Graphics3D[{Text[Style[Style[\"lbl\", Background -> Yellow], 18], \
       {0, 0, 0}, Background -> Red]}]",
    ] {
      let out = svg(code);
      let rect = out
        .find("fill=\"rgb(255,255,0)\"")
        .unwrap_or_else(|| panic!("no panel for {code}: {out}"));
      let text = out.rfind("<text ").unwrap();
      assert!(rect < text, "panel drawn over the label: {out}");
      assert!(!out.contains("fill=\"rgb(255,0,0)\"/>"), "{out}");
    }
    let plain = svg("Graphics3D[{Text[Style[\"a\", Red], {0, 0, 0}]}]");
    assert!(!plain.contains("<rect x="), "{plain}");
  }

  /// The `x` and `y` attributes of the `<text>` element drawing `label`.
  fn text_xy(svg: &str, label: &str) -> (f64, f64) {
    let end = svg.find(&format!(">{label}<")).expect(label);
    let tag = &svg[svg[..end].rfind("<text").unwrap()..end];
    let attr = |name: &str| -> f64 {
      let k = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
      tag[k..k + tag[k..].find('"').unwrap()].parse().unwrap()
    };
    (attr("x"), attr("y"))
  }

  // Points and labels anchored outside an explicit range are not drawn;
  // a wider range brings the label back.
  #[test]
  fn points_and_text_outside_the_range_are_dropped() {
    let clipped = svg(
      "Graphics3D[{Text[\"far\", {0, 0, 5}], Text[\"near\", {0, 0, 0}], \
       Point[{0, 0, 0}], Point[{3, 3, 3}]}, PlotRange -> 1]",
    );
    assert!(text_xy(&clipped, "near").1 > 0.0, "{clipped}");
    assert!(!clipped.contains(">far<"), "{clipped}");
    let shown = svg(
      "Graphics3D[{Text[\"far\", {0, 0, 5}], Point[{0, 0, 0}]}, \
       PlotRange -> 6]",
    );
    assert!(text_xy(&shown, "far").1 > 0.0, "{shown}");
    let one = svg("Graphics3D[{Point[{0, 0, 0}]}, PlotRange -> 1]");
    let two =
      svg("Graphics3D[{Point[{0, 0, 0}], Point[{3, 3, 3}]}, PlotRange -> 1]");
    assert_eq!(one, two);
  }

  /// Axis names placed with `Text` inside the box an explicit `PlotRange`
  /// displays are drawn, those past its padded ends are not.
  #[test]
  fn axis_names_past_the_range_are_clipped() {
    let out = svg(
      "Graphics3D[{Cuboid[{0, 0, 0}, {2, 4, 4}], Text[\"xx\", {2.4, 0, 0}], \
       Text[\"yy\", {0, 4.5, 0}]}, PlotRange -> {{0, 2.5}, {0, 4.2}, {0, 4}}, \
       Boxed -> False, ViewPoint -> {3, 2, 1}, ImagePadding -> 15, \
       ImageSize -> 200]",
    );
    let (xx, _) = text_xy(&out, "xx");
    assert!((0.0..100.0).contains(&xx), "{xx}: {out}");
    assert!(!out.contains(">yy<"), "{out}");
  }
}

mod perspective_axes {
  use super::*;

  /// Every `<text>` element's content and font size.
  fn texts(svg: &str) -> Vec<(String, f64)> {
    svg
      .match_indices("<text")
      .filter_map(|(i, _)| {
        let tag_end = i + svg[i..].find('>')?;
        let tag = &svg[i..tag_end];
        let k = tag.find("font-size=\"")? + 11;
        let size = tag[k..k + tag[k..].find('"')?].parse().ok()?;
        let body = &svg[tag_end + 1..];
        Some((body[..body.find('<')?].to_string(), size))
      })
      .collect()
  }

  /// A scene seen through a `ViewVector` camera keeps its axes: Wolfram
  /// draws them in perspective with their tick labels. Regression: the
  /// axes were dropped from every `ViewVector` view.
  #[test]
  fn view_vector_scenes_keep_their_axes() {
    let with = svg(
      "Graphics3D[Cuboid[], Axes -> True, ViewVector -> {{3, 2, 1.5}, \
       {0, 0, 0}}]",
    );
    let labels: Vec<String> = texts(&with).into_iter().map(|t| t.0).collect();
    for tick in ["0.0", "0.5", "1.0"] {
      assert!(labels.iter().any(|l| l == tick), "{tick}: {labels:?}");
    }
    let without =
      svg("Graphics3D[Cuboid[], ViewVector -> {{3, 2, 1.5}, {0, 0, 0}}]");
    assert!(texts(&without).is_empty(), "{without}");
    // `Axes -> {True, False, False}` keeps only the x axis and its three
    // tick labels.
    let x_only = svg(
      "Graphics3D[Cuboid[], Axes -> {True, False, False}, \
       ViewVector -> {{3, 2, 1.5}, {0, 0, 0}}]",
    );
    assert_eq!(texts(&x_only).len(), 3, "{x_only}");
  }

  /// The axes of a perspective view cross at `AxesOrigin` and take the
  /// tick positions `Ticks` gives.
  #[test]
  fn perspective_axes_follow_axes_origin_and_ticks() {
    let out = svg(
      "Graphics3D[Cuboid[{0, 0, 0}, {2, 4, 4}], Axes -> True, \
       AxesOrigin -> {0, 0, 0}, Ticks -> {{1, 2}, {1, 2, 3}, {2}}, \
       ViewVector -> {{6, 8, 6}, {1, 2, 2}}]",
    );
    let mut labels: Vec<String> =
      texts(&out).into_iter().map(|t| t.0).collect();
    labels.sort();
    assert_eq!(labels, ["1", "1", "2", "2", "2", "3"], "{out}");
  }

  /// `TicksStyle -> 0` names no usable font size, so the tick labels keep
  /// their usual size instead of shrinking to nothing.
  #[test]
  fn a_zero_ticks_style_size_keeps_the_usual_size() {
    for view in ["", ", ViewVector -> {{3, 2, 1.5}, {0, 0, 0}}"] {
      let out = svg(&format!(
        "Graphics3D[Cuboid[], Axes -> True, TicksStyle -> 0{view}]"
      ));
      let sizes: Vec<f64> = texts(&out).into_iter().map(|t| t.1).collect();
      assert!(!sizes.is_empty(), "{out}");
      assert!(sizes.iter().all(|&s| s > 1.0), "{sizes:?}");
    }
  }
}

mod outlines {
  use super::*;

  // A point at the corner of a solid turned away from the viewer is
  // hidden by the faces meeting there, which lie wholly in front of it
  // (wolframscript draws no dot over them). A point on the corner nearest
  // the viewer, or inside a face, is still drawn over the faces.
  #[test]
  fn a_point_on_a_far_corner_is_hidden_by_the_faces_in_front() {
    for (corner, view) in [
      ("{0, 0, 0}", ""),
      ("{1, 0, 0}", ", ViewPoint -> {-2, -1.5, 1.2}"),
    ] {
      let s = svg(&format!(
        "Graphics3D[{{Cuboid[{{0, 0, 0}}, {{1, 1, 1}}], PointSize[0.05], \
         Red, Point[{corner}], Green, Point[{{0.5, 0, 0.5}}]}}, \
         Boxed -> False{view}]"
      ));
      let lines: Vec<&str> = s.lines().collect();
      let attr = |l: &str, name: &str| -> f64 {
        let rest =
          &l[l.find(&format!(" {name}=\"")).unwrap() + name.len() + 3..];
        rest[..rest.find('"').unwrap()].parse().unwrap()
      };
      let dot = |color: &str| {
        let n = lines
          .iter()
          .position(|l| l.starts_with("<circle") && l.contains(color))
          .unwrap();
        (n, attr(lines[n], "cx"), attr(lines[n], "cy"))
      };
      // The draw positions of the faces with a corner at, or containing,
      // a point on screen.
      let faces = |x: f64, y: f64, inside: bool| -> Vec<usize> {
        lines
          .iter()
          .enumerate()
          .filter(|(_, l)| l.starts_with("<polygon"))
          .filter(|(_, l)| {
            let pts: Vec<(f64, f64)> = l
              .split("points=\"")
              .nth(1)
              .unwrap()
              .split('"')
              .next()
              .unwrap()
              .split(' ')
              .map(|p| {
                let (a, b) = p.split_once(',').unwrap();
                (a.parse().unwrap(), b.parse().unwrap())
              })
              .collect();
            if !inside {
              return pts.iter().any(|p| (p.0 - x).hypot(p.1 - y) < 1.0);
            }
            let mut odd = false;
            for i in 0..pts.len() {
              let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
              if (a.1 > y) != (b.1 > y)
                && x < a.0 + (y - a.1) * (b.0 - a.0) / (b.1 - a.1)
              {
                odd = !odd;
              }
            }
            odd
          })
          .map(|(n, _)| n)
          .collect()
      };
      let (red, rx, ry) = dot("rgb(255,0,0)");
      assert!(
        faces(rx, ry, false).iter().any(|&f| f > red),
        "far corner dot drawn over all faces at it: {s}"
      );
      let (green, gx, gy) = dot("rgb(0,255,0)");
      let under = faces(gx, gy, true);
      assert_ne!(under, Vec::<usize>::new());
      assert!(
        under.iter().all(|&f| f < green),
        "face center dot hidden: {s}"
      );
    }
    let s = svg(
      "Graphics3D[{Cuboid[{0, 0, 0}, {1, 1, 1}], PointSize[0.05], Red, \
       Point[{1, 0, 1}]}, Boxed -> False]",
    );
    assert!(s.find("<circle").unwrap() > s.rfind("<polygon").unwrap());
  }

  // Cylinder and cone rims are outlined by the default edge, like
  // wolframscript's; `EdgeForm[]` removes them.
  #[test]
  fn rims_are_outlined_by_default() {
    let lines = |s: &str| s.lines().filter(|l| l.starts_with("<line ")).count();
    let plain = svg("Graphics3D[Cylinder[], Boxed -> False]");
    let bare = svg("Graphics3D[{EdgeForm[], Cylinder[]}, Boxed -> False]");
    assert!(lines(&plain) > 10, "{plain}");
    assert_eq!(lines(&bare), 0);
    let cone = svg("Graphics3D[Cone[], Boxed -> False]");
    assert!(lines(&cone) > 10, "{cone}");
  }

  // A large face pierced by a thin cylinder is ordered against it by
  // cutting the cylinder's small facets along the face's plane, not by
  // cutting the face along the plane of every facet near the piercing,
  // which fanned it into slivers whose seams showed.
  #[test]
  fn a_face_pierced_by_a_thin_cylinder_stays_whole() {
    for (cylinder, face) in [
      (
        "Cylinder[{{-0.5, 0, 0.3}, {1.5, 0, 0.3}}, 0.02]",
        "Polygon[{{0, 0, 1}, {1, -0.7, 0}, {1, 0.7, 0}}]",
      ),
      (
        "Cylinder[{{0, 0, -1}, {0, 0, 2}}, 0.03]",
        "Polygon[{{0, 0, 0}, {1, -0.7, 0}, {1, 0.7, 0.5}}]",
      ),
    ] {
      let s = svg(&format!(
        "Graphics3D[{{{cylinder}, {{Black, Glow[Red], {face}}}}}, \
         Boxed -> False, ViewPoint -> {{3, -4, 1}}]"
      ));
      assert_eq!(s.matches("fill=\"rgb(255,0,0)\"").count(), 1, "{face}");
    }
  }

  // A three-channel `CMYKColor[c, m, y]` (no black channel) is a valid
  // glow color too: it lights the sphere evenly instead of being ignored.
  #[test]
  fn glow_takes_a_three_channel_cmyk_color() {
    let plain = svg("Graphics3D[{Yellow, Sphere[]}, Boxed -> False]");
    let glowing = svg(
      "Graphics3D[{Yellow, Glow[CMYKColor[0, 0, 0.15]], Sphere[]}, \
       Boxed -> False]",
    );
    let lit = |s: &str| s.matches("fill=\"rgb(255,255,217)\"").count();
    assert_eq!(lit(&plain), 0, "{plain}");
    assert!(lit(&glowing) > 100, "{glowing}");
  }

  // Two faces crossing along a line through a corner of each are cut
  // there to be depth-sorted. The cut is not part of either outline, so no
  // dark line is drawn along it (here the vertical line x = 189.7).
  #[test]
  fn a_cut_through_a_corner_is_not_outlined() {
    let s = svg(
      "Graphics3D[{Polygon[{{-1, 0, -1}, {1, 0, -1}, {0, 0, 1}}], \
       Polygon[{{0, -1, -1}, {0, 1, -1}, {0, 0, 1}}]}, Boxed -> False]",
    );
    assert_eq!(polygon_count(&s), 4, "{s}");
    let outline: Vec<&str> =
      s.lines().filter(|l| l.starts_with("<line ")).collect();
    // Each piece keeps the two outline edges it got from its face.
    assert_eq!(outline.len(), 8, "{s}");
    assert!(
      s.lines()
        .filter(|l| l.starts_with("<polygon"))
        .all(|l| !l.contains("stroke=\"rgb(0,0,0)\"")),
      "{s}"
    );
    let x = |l: &str, attr: &str| {
      l.split(&format!("{attr}=\""))
        .nth(1)
        .and_then(|r| r.split('"').next())
        .map(str::to_string)
    };
    assert!(
      outline.iter().all(|l| x(l, "x1") != x(l, "x2")),
      "a line runs along the cut: {s}"
    );
  }

  // Faces that share an edge only up to the precision of their data (a
  // corner a millionth off the other face's plane) are not cut into
  // slivers against each other.
  #[test]
  fn faces_meeting_up_to_rounding_are_not_cut() {
    let s = svg(
      "Graphics3D[{Polygon[{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}], \
       Polygon[{{0, 0, -1*^-6}, {1, 0, 1*^-6}, {1, 0.8, 0.3}, {0, 0.8, 0.3}}]}, \
       ViewPoint -> {0.3, 2, 3}, Boxed -> False]",
    );
    assert_eq!(polygon_count(&s), 4, "{s}");
  }

  // Rods that only cross on screen are not cut along each other's facet
  // planes: such cuts used up a facet's piece budget before the slab the
  // rod really passes through could cut it, so the rod showed through the
  // slab's side.
  #[test]
  fn crossing_rods_that_do_not_touch_are_not_cut() {
    let scene = |prims: &str| {
      polygon_count(&svg(&format!(
        "Graphics3D[{{EdgeForm[], {prims}}}, Boxed -> False, \
         ViewPoint -> {{-2.5, 2, 2}}]"
      )))
    };
    // Rod and bar each span the whole scene (23 units) on their own, so a
    // `Cylinder`'s scene-span ring cap cuts them the same in every scene.
    let slab = "Cuboid[{-6, -9, -4.5}, {6, 6, -3.5}]";
    let rod = "Cylinder[{{-4.5, -8, -12}, {-4.5, -8, 10}}, 0.5]";
    let bar = "Cylinder[{{-7.5, -11, 8.5}, {-7.5, 11, 8.5}}, 0.5]";
    let pierced = scene(&format!("{slab}, {rod}"));
    let alone = scene(bar);
    let all = scene(&format!("{slab}, {rod}, {bar}"));
    assert_eq!(all, pierced + alone);
  }

  // A rod through a slab is still cut by the slab's planes in a scene
  // with many other triangles: the split budget used to assume every
  // triangle could become the maximum number of pieces, keeping all but
  // the last few thousand triangles whole.
  #[test]
  fn a_pierced_slab_is_split_in_a_busy_scene() {
    let scene = |prims: &str| {
      polygon_count(&svg(&format!(
        "Graphics3D[{{EdgeForm[], {prims}}}, Boxed -> False, \
         ViewPoint -> {{-2.5, 2, 2}}]"
      )))
    };
    let pierced = "Cylinder[{{-4.5, -8, -12}, {-4.5, -8, 7}}, 0.5], \
                   Cuboid[{-6, -9, -4.5}, {6, 6, -3.5}]";
    let busy = "Table[Sphere[{40 + 3 i, 40, 0}, 1], {i, 24}]";
    let (a, b, both) = (
      scene(pierced),
      scene(busy),
      scene(&format!("{pierced}, {busy}")),
    );
    assert!(b > 6000, "{b}");
    // The far spheres change the scale, which can shift a few slivers;
    // an uncut rod would leave the scene hundreds of pieces short.
    assert!(both.abs_diff(a + b) <= 16, "{both} vs {a} + {b}");
  }

  // The far side of an opaque closed solid is not drawn, so it cannot be
  // painted over its near side.
  #[test]
  fn hidden_facets_of_a_closed_solid_are_dropped() {
    let opaque = polygon_count(&svg("Graphics3D[Sphere[], Boxed -> False]"));
    let glassy = polygon_count(&svg(
      "Graphics3D[{Opacity[0.5], Sphere[]}, Boxed -> False]",
    ));
    assert!(opaque < glassy * 3 / 4, "{opaque} vs {glassy}");
  }

  // A translucent line drawn in pieces joins them with butt caps, so the
  // overlaps do not darken into dots.
  #[test]
  fn translucent_line_pieces_have_butt_caps() {
    let s = svg("Graphics3D[{Opacity[0.5], Line[{{0, 0, 0}, {1, 1, 1}}]}]");
    assert!(s.contains("stroke-linecap=\"butt\""), "{s}");
    let s = svg("Graphics3D[Line[{{0, 0, 0}, {1, 1, 1}}]]");
    assert!(
      s.lines()
        .filter(|l| l.contains("stroke=\"black\""))
        .all(|l| l.contains("stroke-linecap=\"round\""))
    );
  }

  // The depth-sorting pieces of a translucent line are joined back into
  // one stroke: as separate elements, every joint shows an anti-aliasing
  // notch where the background bleeds through.
  #[test]
  fn translucent_line_is_one_stroke() {
    for line in [
      "Line[{{0, 0, 0}, {1, 1, 1}}]",
      "Line[{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {1, 1, 1}}]",
    ] {
      let s = svg(&format!(
        "Graphics3D[{{Opacity[0.5], Thickness[0.02], {line}}}, Boxed -> False]"
      ));
      assert_eq!(s.matches("<polyline ").count(), 1, "{line}: {s}");
      assert_eq!(s.matches("<line ").count(), 0, "{line}: {s}");
    }
    // Two separate lines stay two strokes.
    let s = svg(
      "Graphics3D[{Opacity[0.5], Line[{{0, 0, 0}, {1, 0, 0}}], \
       Line[{{0, 1, 1}, {1, 1, 1}}]}, Boxed -> False]",
    );
    assert_eq!(s.matches("<polyline ").count(), 2, "{s}");
  }

  /// A curve lying on a curved translucent surface, drawn with the given
  /// style, seen with whatever `extra` primitives the scene has.
  fn curve_on_a_surface(style: &str, extra: &str) -> String {
    svg(&format!(
      "Show[{{Plot3D[1 - x^2/4 + y/5, {{x, -1, 1}}, {{y, -1, 1}}, \
         PlotStyle -> Opacity[0.7], Mesh -> None], \
       ParametricPlot3D[{{x, x/2, 1 - x^2/4 + x/10}}, {{x, -1, 1}}, \
         PlotStyle -> {{{style}}}], Graphics3D[{{{extra}}}]}}, \
       PlotRange -> {{{{-1, 1}}, {{-1, 1}}, {{0, 2}}}}]"
    ))
  }

  // A wide translucent curve lying on a surface is one stroke, not one per
  // facet it runs across: the cuts show as seams, and the facets drawn
  // between two pieces bite notches out of the stroke.
  #[test]
  fn wide_translucent_curve_on_a_surface_is_not_cut_up() {
    let s = curve_on_a_surface("Opacity[0.75], Red, Thickness[0.015]", "");
    assert_eq!(s.matches("stroke=\"rgb(255,0,0)\"").count(), 1, "{s}");
  }

  // Joining the pieces of such a curve does not lift it over a line that
  // crosses in front of it.
  #[test]
  fn wide_translucent_curve_stays_beneath_a_nearer_line() {
    let s = curve_on_a_surface(
      "Opacity[0.75], Red, Thickness[0.015]",
      "Blue, Thickness[0.01], Line[{{0, -1, 1.6}, {0, 1, 1.6}}]",
    );
    let last_red = s.rfind("stroke=\"rgb(255,0,0)\"").expect("curve");
    let last_blue = s.rfind("stroke=\"rgb(0,0,255)\"").expect("line");
    assert!(last_red < last_blue, "{s}");
  }

  // The part of a wide translucent line behind an opaque face stays hidden
  // when its pieces are joined.
  #[test]
  fn wide_translucent_line_through_an_opaque_face_is_partly_hidden() {
    let s = svg(
      "Graphics3D[{{Opacity[0.5], Red, Thickness[0.02], \
       Line[{{0, 0, -1}, {0, 0, 1}}]}, \
       {Green, Polygon[{{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}}]}}, \
       Boxed -> False, Lighting -> None]",
    );
    let face = s.find("<polygon").expect("face");
    let red = "stroke=\"rgb(255,0,0)\"";
    assert!(s[..face].contains(red), "{s}");
    assert!(s[face..].contains(red), "{s}");
  }

  // An opaque line is joined back into one stroke as well: drawn as many
  // pieces, the overlapping round caps of a finely sampled curve pile up
  // their anti-aliased edges until a thin line looks bold.
  #[test]
  fn opaque_line_is_one_stroke() {
    for line in [
      "Line[{{0, 0, 0}, {1, 1, 1}}]",
      "Line[{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {1, 1, 1}}]",
      "Line[Table[{Cos[t], Sin[t], t/10}, {t, 0, 2 Pi, Pi/100}]]",
    ] {
      for directives in ["", "Red, Thickness[0.01], "] {
        let s = svg(&format!(
          "Graphics3D[{{{directives}{line}}}, Boxed -> False]"
        ));
        assert_eq!(s.matches("<polyline ").count(), 1, "{line}: {s}");
        assert_eq!(s.matches("<line ").count(), 0, "{line}: {s}");
        assert!(s.contains("stroke-linecap=\"round\""), "{line}: {s}");
        assert!(!s.contains(" opacity="), "{line}: {s}");
      }
    }
  }

  // Segments that are already short on screen are not cut into further
  // depth-sorting pieces, so a densely sampled curve keeps about one
  // vertex per sample instead of eight.
  #[test]
  fn dense_line_is_not_subdivided() {
    let samples = 2001;
    let s = svg(&format!(
      "Graphics3D[Line[Table[{{Cos[t], Sin[t], t/10}}, \
       {{t, 0, 2 Pi, 2 Pi/{}}}]], Boxed -> False]",
      samples - 1
    ));
    let points = s
      .split("points=\"")
      .nth(1)
      .and_then(|p| p.split('"').next())
      .map_or(0, |p| p.split_whitespace().count());
    assert!(
      (samples..=samples + 64).contains(&points),
      "{points} vertices for {samples} samples"
    );
    // A long segment is still cut, so faces can be ordered against it.
    let s = svg(
      "Graphics3D[{Line[{{0, 0, 0}, {1, 1, 1}}], \
       Polygon[{{0, 1, 0}, {1, 0, 0}, {1, 1, 1}}]}, Boxed -> False]",
    );
    let points = s
      .split("<polyline points=\"")
      .skip(1)
      .map(|p| p.split('"').next().unwrap_or("").split_whitespace().count())
      .sum::<usize>();
    assert!(points > 2, "{s}");
  }

  // The triangles a translucent polygon is cut into are filled as one
  // path, so no light seam runs along the cut.
  #[test]
  fn translucent_polygon_is_one_fill() {
    for prims in [
      "EdgeForm[], Opacity[0.75], \
       Polygon[{{-1, -1, 0}, {-1, 1, 0}, {1, 1, 0}, {1, -1, 0}}]",
      "Opacity[0.5], Red, \
       Polygon[{{0, 0, 0}, {2, 0, 0}, {3, 1, 0}, {2, 2, 0}, {0, 2, 0}}]",
    ] {
      let s = svg(&format!("Graphics3D[{{{prims}}}, Boxed -> False]"));
      assert_eq!(s.matches("<path d=\"M").count(), 1, "{prims}: {s}");
      assert_eq!(s.matches("<polygon ").count(), 0, "{prims}: {s}");
    }
    // An opaque polygon keeps its own-color seam stroke instead.
    let s = svg(
      "Graphics3D[Polygon[{{-1, -1, 0}, {-1, 1, 0}, {1, 1, 0}, {1, -1, 0}}], \
       Boxed -> False]",
    );
    assert!(!s.contains("<path d=\"M"), "{s}");
  }

  // The fan pieces of each translucent cap of a solid are drawn one after
  // another and filled as one path, even where the depth sort would
  // interleave the two caps of a thin disk (their pieces at alternating
  // depths), so no seams radiate from the cap's center.
  #[test]
  fn translucent_caps_are_one_fill_each() {
    let pieces = |path: &str| path.matches('M').count();
    for (prims, view) in [
      (
        "Opacity[0.8], Red, Cylinder[{{0, 0, 0}, {0, 0, 0.2}}, 5]",
        "{0, -3, 1.8}",
      ),
      (
        "Opacity[0.5], Red, Cylinder[{{0, 0, 0}, {0, 0, 1}}, 3]",
        "{1.3, -2.4, 2}",
      ),
    ] {
      let s = svg(&format!(
        "Graphics3D[{{{prims}}}, ViewPoint -> {view}, Boxed -> False]"
      ));
      let cap_paths = s
        .split("<path d=\"")
        .skip(1)
        .filter(|p| pieces(p.split('"').next().unwrap()) > 4)
        .count();
      assert_eq!(cap_paths, 2, "{prims}: {s}");
      // No cap piece is left over as a polygon of its own.
      assert!(
        !s.split("<polygon ").skip(1).any(|p| p
          .split("/>")
          .next()
          .unwrap()
          .contains("rgb(255,0,0)")),
        "{prims}: {s}"
      );
    }
  }

  /// The element drawn topmost at the point `(x, y)` of `svg`: whether it is
  /// a `<polygon>` (rather than a `<line>`) and its markup.
  fn topmost_at(svg: &str, (x, y): (f64, f64)) -> Option<(bool, String)> {
    let attr = |line: &str, name: &str| -> f64 {
      line
        .split(&format!(" {name}=\""))
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .and_then(|v| v.parse().ok())
        .unwrap_or(f64::NAN)
    };
    let mut top = None;
    for line in svg.lines() {
      if let Some(rest) = line.strip_prefix("<polygon points=\"") {
        let pts: Vec<(f64, f64)> = rest
          .split('"')
          .next()
          .unwrap()
          .split_whitespace()
          .filter_map(|p| p.split_once(','))
          .map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap()))
          .collect();
        let mut odd = false;
        for (i, &(x1, y1)) in pts.iter().enumerate() {
          let (x2, y2) = pts[(i + 1) % pts.len()];
          if (y1 > y) != (y2 > y) && x < x1 + (y - y1) * (x2 - x1) / (y2 - y1) {
            odd = !odd;
          }
        }
        if odd {
          top = Some((true, line.to_string()));
        }
      } else if line.starts_with("<line ") {
        let [x1, y1, x2, y2] = ["x1", "y1", "x2", "y2"].map(|n| attr(line, n));
        let (dx, dy) = (x2 - x1, y2 - y1);
        let t = (((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy))
          .clamp(0.0, 1.0);
        if (x1 + t * dx - x).hypot(y1 + t * dy - y) < 1.0 {
          top = Some((false, line.to_string()));
        }
      }
    }
    top
  }

  /// Regression: a face cut where a nearly coincident face of another solid
  /// passes through it (a rhombohedron glued onto a rhombic icosahedron
  /// with rounded coordinates) met its neighbors along only pieces of their
  /// edges, and a dropped sliver left one of its cuts unshared. The edges
  /// on the far side of both solids then counted as visible, and stubs of
  /// them were painted over the faces in front.
  #[test]
  fn far_edges_stay_hidden_behind_a_face_cut_by_a_glued_solid() {
    let s = svg(
      "Graphics3D[{GraphicsComplex[{{1.37643, -1.89441, 1.05143}, \
       {1.70135, -0.89440, 1.57717}, {1.05151, -0.89440, 0.52570}, \
       {1.37643, 0.10560, 1.05144}, {2.22709, -1.27637, 0.52570}, \
       {2.55201, -0.27636, 1.05144}, {1.90217, -0.27636, -0.00003}, \
       {2.22709, 0.72364, 0.52571}}, Polygon[{{1, 3, 7, 5}, {6, 8, 4, 2}, \
       {5, 6, 2, 1}, {3, 4, 8, 7}, {1, 2, 4, 3}, {7, 8, 6, 5}}]], Yellow, \
       GraphicsComplex[{{2.75281, -0.89442, 2.10291}, {3.60347, -0.27638, \
       1.57718}, {1.70135, -0.89442, 1.57718}, {2.55200, -0.27638, \
       1.05145}, {3.07774, 0.10558, 2.62865}, {1.90216, -0.27638, \
       2.62865}, {3.92839, 0.72362, 2.10291}, {0.85069, -0.27638, \
       2.10291}, {3.27855, 0.72362, 1.05145}, {1.37642, 0.10558, \
       1.05145}, {2.22708, 0.72362, 0.52571}, {2.22708, 0.72362, \
       3.15438}, {3.07774, 1.34166, 2.62865}, {1.17561, 0.72362, \
       2.62865}, {3.60347, 1.72363, 1.57718}, {0.52577, 0.72362, \
       1.57718}, {2.55200, 1.72363, 1.05145}, {1.37642, 1.34166, \
       1.05145}, {1.90216, 1.72363, 2.62865}, {2.75281, 2.34167, \
       2.10291}, {0.85069, 1.72363, 2.10291}, {1.70135, 2.34167, \
       1.57718}}, Polygon[{{20, 13, 7, 15}, {21, 16, 8, 14}, {7, 5, 1, \
       2}, {8, 3, 1, 6}, {21, 19, 20, 22}, {12, 6, 1, 5}, {13, 12, 5, 7}, \
       {14, 8, 6, 12}, {20, 19, 12, 13}, {21, 14, 12, 19}, {7, 2, 9, 15}, \
       {18, 16, 21, 22}, {1, 3, 4, 2}, {10, 3, 8, 16}, {20, 15, 17, 22}, \
       {4, 3, 10, 11}, {2, 4, 11, 9}, {11, 10, 16, 18}, {9, 11, 17, 15}, \
       {17, 11, 18, 22}}]], Green, GraphicsComplex[{{2.22708, 0.72362, \
       -0.06207}, {2.22708, 0.72362, 1.11350}, {2.06462, 1.22362, \
       0.26285}, {2.38954, 0.22362, 0.78858}, {2.06462, 0.22362, \
       0.26285}, {2.65240, 0.41461, 0.26285}, {1.80175, 1.03264, \
       0.78858}, {2.38954, 1.22362, 0.78858}, {1.70135, 0.72362, \
       0.26285}, {2.65240, 1.03264, 0.26285}, {1.80175, 0.41461, \
       0.78858}, {2.75281, 0.72362, 0.78858}}, Polygon[{{2, 12, 8}, {2, \
       8, 7}, {2, 7, 11}, {2, 11, 4}, {2, 4, 12}, {5, 9, 1}, {6, 5, 1}, \
       {10, 6, 1}, {3, 10, 1}, {9, 3, 1}, {12, 10, 8}, {8, 3, 7}, {7, 9, \
       11}, {11, 5, 4}, {4, 6, 12}, {5, 11, 9}, {6, 4, 5}, {10, 12, 6}, \
       {3, 8, 10}, {9, 7, 3}}]]}, Boxed -> False, ViewPoint -> {0, 0, \
       -100}, ViewAngle -> 0.01]",
    );
    // Inside the rhombohedron's front face, and inside a front face of the
    // rhombic icosahedron, where far edges ran behind them.
    for probe in [(134.0, 75.0), (108.0, 221.0)] {
      let (is_face, top) = topmost_at(&s, probe).expect("something drawn");
      assert!(is_face, "{probe:?} shows {top}: {s}");
    }
  }
}

mod ticks {
  use super::*;

  // Automatic ticks share the decimals their step needs.
  #[test]
  fn tick_labels_share_their_decimals() {
    let s = svg("Plot3D[Sin[x] Cos[y], {x, -3, 3}, {y, -3, 3}]");
    for label in [">-0.5</text>", ">0.0</text>", ">0.5</text>", ">1.0</text>"] {
      assert!(s.contains(label), "missing {label}");
    }
  }

  // Regression: `Ticks -> False` drew the automatic ticks; like `None`,
  // it leaves every axis without tick labels.
  #[test]
  fn ticks_false_draws_no_tick_labels() {
    for ticks in ["False", "None", "{False, False, False}"] {
      let s = svg(&format!(
        "Plot3D[x + y, {{x, 0, 1}}, {{y, 0, 1}}, Ticks -> {ticks}]"
      ));
      assert!(!s.contains("<text"), "Ticks -> {ticks}: {s}");
    }
    let s = svg(
      "Plot3D[x + y, {x, 0, 1}, {y, 0, 1}, Ticks -> {False, Automatic, False}]",
    );
    assert!(s.contains(">0.5</text>"), "{s}");
  }

  // `{x, label}` pairs in `Ticks` label the tick with their label.
  #[test]
  fn explicit_tick_labels_are_drawn() {
    let s = svg(
      "Graphics3D[Cuboid[{0, 0, 0}, {2, 2, 2}], Axes -> True, \
       Ticks -> {{0, 1, 2}, {0, 2}, {{0, \"low\"}, {2, \"high\"}}}]",
    );
    assert!(
      s.contains(">low</text>") && s.contains(">high</text>"),
      "{s}"
    );
  }

  // Regression: exact fractional tick positions were labeled with their
  // decimal values ("0.333333"); like on a 2-D axis they are set in
  // TraditionalForm, numerator stacked over denominator.
  #[test]
  fn fractional_tick_positions_are_stacked_fractions() {
    let s = svg(
      "Graphics3D[Cuboid[{0, 0, 0}, {1, 1, 1}], Axes -> True, \
       Ticks -> {{0, 1/6, 1/3}, {{2/5, 2/5}}, {0, -1/2 + 1, 1}}]",
    );
    assert!(!s.contains("0.333333") && !s.contains("0.166667"), "{s}");
    assert!(
      !s.contains(">0.4</text>") && !s.contains(">0.5</text>"),
      "{s}"
    );
    // One typeset picture per fraction: 1/6, 1/3, 2/5 and 1/2.
    assert_eq!(s.matches(") scale(").count(), 4, "{s}");
    for digit in [">6</text>", ">3</text>", ">5</text>", ">2</text>"] {
      assert!(s.contains(digit), "missing {digit}: {s}");
    }
    // Integer and decimal positions keep their plain labels.
    assert!(s.contains(">0</text>") && s.contains(">1</text>"), "{s}");
  }

  // A hidden edge that only meets a visible face at that face's corner
  // stays under the face: no stub of it is painted over the face.
  #[test]
  fn hidden_line_touching_a_face_corner_stays_hidden() {
    let s = svg(
      "Graphics3D[{Red, Line[{{0, 0, 0}, {0, 0, 1}}], White, Cuboid[]}, \
       ViewPoint -> {3, 3, 1}, Boxed -> False]",
    );
    let lines: Vec<&str> = s.lines().collect();
    let last_red = lines
      .iter()
      .rposition(|l| l.contains("stroke=\"rgb(255,0,0)\""))
      .expect("red line pieces");
    // The top face's two triangles start at its far corner, where the
    // hidden edge ends; both are painted over every piece of it.
    let top_face: Vec<usize> = lines
      .iter()
      .enumerate()
      .filter(|(_, l)| l.starts_with("<polygon points=\"180.0,6.1 "))
      .map(|(i, _)| i)
      .collect();
    assert_eq!(top_face.len(), 2, "{s}");
    assert!(top_face.iter().all(|&i| i > last_red), "{s}");
  }

  // A hidden edge that touches a neighboring visible face at its end is
  // not lifted over the face that hides the rest of it.
  #[test]
  fn hidden_line_touching_a_neighbor_face_stays_hidden() {
    let s = svg(
      "Graphics3D[{Red, Line[{{1, 0, 1}, {0, 0, 1}}], White, \
       Cuboid[{0, 0, 1}], Cuboid[{1, 0, 0}]}, ViewPoint -> {3, 3, 1}, \
       Boxed -> False]",
    );
    let lines: Vec<&str> = s.lines().collect();
    let last_red = lines
      .iter()
      .rposition(|l| l.contains("stroke=\"rgb(255,0,0)\""))
      .expect("red line pieces");
    // The upper cube's front-left face, which the edge runs behind.
    let hiding_face = lines
      .iter()
      .position(|l| {
        // Its fill may reach across the internal cut by extra corners.
        l.starts_with("<polygon points=\"134.1,170.5 ")
          && l.contains(" 245.4,196.0 247.0,32.6 ")
      })
      .expect("hiding face");
    assert!(last_red < hiding_face, "{s}");
  }

  // A long outline edge is placed in the draw order piece by piece.
  // Regression: it was placed from five samples along its whole length,
  // so a box hiding the far edge of a wide floor only between two of them
  // went unnoticed, and a face lying on the floor at one of the samples
  // (drawn after the box, being nearer) lifted the whole edge over the box.
  #[test]
  fn long_outline_edge_stays_hidden_between_its_samples() {
    let s = svg(
      "Graphics3D[{{EdgeForm[Red], \
       Polygon[{{7, -2, 0}, {7, 2, 0}, {-7, 2, 0}, {-7, -2, 0}}]}, \
       {Blue, EdgeForm[None], \
       Polygon[{{3.2, -8, 0}, {4, -8, 0}, {4, 2, 0}, {3.2, 2, 0}}]}, \
       {Green, Cuboid[{1, -2, 0}, {2.8, 2, 0.5}]}}, Boxed -> False]",
    );
    let number = |text: &str| text.parse::<f64>().expect("number");
    let attr = |line: &str, name: &str| {
      let rest = line
        .split(&format!(" {name}=\""))
        .nth(1)
        .expect("attribute");
      rest.split('"').next().unwrap().to_string()
    };
    // Even-odd test of a point against a polygon.
    let inside = |poly: &[(f64, f64)], (x, y): (f64, f64)| {
      let mut odd = false;
      for (i, &(x1, y1)) in poly.iter().enumerate() {
        let (x2, y2) = poly[(i + 1) % poly.len()];
        if (y1 > y) != (y2 > y) && x < x1 + (y - y1) * (x2 - x1) / (y2 - y1) {
          odd = !odd;
        }
      }
      odd
    };
    // The box's faces painted so far, and the floor's edge lines.
    let mut box_faces: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut edge_lines = 0;
    for line in s.lines() {
      if line.starts_with("<polygon") {
        let rgb: Vec<f64> = attr(line, "fill")
          .trim_start_matches("rgb(")
          .trim_end_matches(')')
          .split(',')
          .map(number)
          .collect();
        if rgb[1] > rgb[0] + 20.0 && rgb[1] > rgb[2] + 20.0 {
          box_faces.push(
            attr(line, "points")
              .split(' ')
              .map(|p| {
                let (x, y) = p.split_once(',').expect("point");
                (number(x), number(y))
              })
              .collect(),
          );
        }
      } else if line.starts_with("<line")
        && line.contains("stroke=\"rgb(255,0,0)\"")
      {
        edge_lines += 1;
        let [x1, y1, x2, y2] =
          ["x1", "y1", "x2", "y2"].map(|name| number(&attr(line, name)));
        for step in 0..=20 {
          let t = step as f64 / 20.0;
          let (x, y) = (x1 + t * (x2 - x1), y1 + t * (y2 - y1));
          // Well inside a face: the box's own corners touch the edge.
          let covered = box_faces.iter().any(|face| {
            [(3.0, 0.0), (-3.0, 0.0), (0.0, 3.0), (0.0, -3.0)]
              .iter()
              .all(|(dx, dy)| inside(face, (x + dx, y + dy)))
          });
          assert!(!covered, "edge drawn over the box at ({x}, {y}): {s}");
        }
      }
    }
    assert!(!box_faces.is_empty(), "{s}");
    // The far edge is drawn in several pieces, the others in one or more.
    assert!(edge_lines > 4, "{s}");
  }

  // The far edge of a floor passes behind a roller lying on it and comes
  // out beyond the roller's end. Regression: the piece of the edge that is
  // only partly hidden was drawn whole, up to 23 pixels across the roller.
  #[test]
  fn outline_edge_stops_where_a_roller_starts_to_hide_it() {
    let attr = |line: &str, name: &str| {
      let rest = line.split(&format!(" {name}=\"")).nth(1);
      let value = rest.expect("attribute").split('"').next();
      value.expect("value").to_string()
    };
    // Even-odd test of a point against a polygon.
    let inside = |poly: &[(f64, f64)], (x, y): (f64, f64)| {
      let mut odd = false;
      for (i, &(x1, y1)) in poly.iter().enumerate() {
        let (x2, y2) = poly[(i + 1) % poly.len()];
        if (y1 > y) != (y2 > y) && x < x1 + (y - y1) * (x2 - x1) / (y2 - y1) {
          odd = !odd;
        }
      }
      odd
    };
    for x in ["1.2", "1.6", "2.1", "2.5", "2.9", "3.4"] {
      let s = svg(&format!(
        "Graphics3D[{{{{Blue, EdgeForm[Red], \
         Polygon[{{{{0, 0, 0}}, {{4, 0, 0}}, {{4, 2, 0}}, {{0, 2, 0}}}}]}}, \
         {{Yellow, EdgeForm[None], \
         Cylinder[{{{{{x}, 0, 1/6}}, {{{x}, 2, 1/6}}}}, 1/6]}}}}, \
         ViewPoint -> {{3, -4, 1}}, Boxed -> False, ImageSize -> 400]"
      ));
      // The roller's facets painted so far (the only smoothly shaded ones),
      // and the length of the floor's edges drawn over them.
      let mut facets: Vec<Vec<(f64, f64)>> = Vec::new();
      let (mut across, mut visible) = (0.0_f64, 0.0);
      for line in s.lines() {
        if line.starts_with("<polygon") && attr(line, "fill").contains("url(") {
          let points = attr(line, "points");
          let points = points.split(' ').map(|p| {
            let (x, y) = p.split_once(',').expect("point");
            (x.parse().expect("number"), y.parse().expect("number"))
          });
          facets.push(points.collect());
        } else if line.starts_with("<line ")
          && attr(line, "stroke") == "rgb(255,0,0)"
        {
          let [x1, y1, x2, y2] = ["x1", "y1", "x2", "y2"]
            .map(|name| attr(line, name).parse::<f64>().expect("number"));
          let length = (x2 - x1).hypot(y2 - y1);
          // Sampled every quarter of a pixel.
          let samples = (length * 4.0).ceil().max(1.0);
          let step = length / samples;
          for i in 0..samples as usize {
            let t = (i as f64 + 0.5) / samples;
            let at = (x1 + t * (x2 - x1), y1 + t * (y2 - y1));
            if facets.iter().any(|f| inside(f, at)) {
              across += step;
            } else {
              visible += step;
            }
          }
        }
      }
      assert!(!facets.is_empty(), "{s}");
      assert!(visible > 200.0, "edges missing at x = {x}: {visible}");
      assert!(
        across < 10.0,
        "edge drawn {across} across the roller at x = {x}"
      );
    }
  }

  // The fan triangles of a translucent cap touch the outline on one side
  // only. Stroking them in their own color overlapped the neighbors along
  // the internal cuts and drew dark spokes across the cap; the outline is
  // stroked on its own.
  #[test]
  fn translucent_triangles_on_the_outline_have_no_seam_stroke() {
    for solid in [
      "Cylinder[]",
      "Cone[]",
      "Cuboid[]",
      "Tube[{{0, 0, 0}, {1, 1, 1}}, 0.2]",
    ] {
      let s = svg(&format!(
        "Graphics3D[{{Opacity[0.5], Red, {solid}}}, Boxed -> False]"
      ));
      let seamed: Vec<&str> = s
        .lines()
        .filter(|l| l.starts_with("<polygon") && l.contains(" opacity=\""))
        .filter(|l| !l.contains("stroke=\"none\""))
        .collect();
      assert!(seamed.is_empty(), "{solid}: {:?}", seamed.first());
      assert!(s.contains(" opacity=\"0.5\""), "{solid}: {s}");
    }
  }

  /// Every corner of the `<polygon>` fills of an SVG.
  fn polygon_points(svg: &str) -> Vec<Vec<(f64, f64)>> {
    svg
      .lines()
      .filter(|l| l.starts_with("<polygon points=\""))
      .map(|l| {
        l["<polygon points=\"".len()..]
          .split('"')
          .next()
          .unwrap()
          .split(' ')
          .map(|p| {
            let (x, y) = p.split_once(',').unwrap();
            (x.parse().unwrap(), y.parse().unwrap())
          })
          .collect()
      })
      .collect()
  }

  /// A sphere far larger than the `PlotRange` box shows only the patch of
  /// its surface inside the box — for one touching the origin, the plane
  /// through it. Regression: the whole sphere was tessellated with facets
  /// millions of units across, so the box cut a slanted chord that lay
  /// well off the surface.
  #[test]
  fn huge_sphere_clipped_by_the_plot_range_stays_on_its_surface() {
    let extent = |s: &str| {
      let pts: Vec<(f64, f64)> =
        polygon_points(s).into_iter().flatten().collect();
      assert!(!pts.is_empty(), "{s}");
      let fold = |f: fn(&(f64, f64)) -> f64, min: bool| {
        pts.iter().map(f).fold(
          if min { f64::MAX } else { f64::MIN },
          if min { f64::min } else { f64::max },
        )
      };
      [
        fold(|p| p.0, true),
        fold(|p| p.0, false),
        fold(|p| p.1, true),
        fold(|p| p.1, false),
      ]
    };
    let opts = "PlotRange -> {{-1, 1}, {-1, 1}, {-1, 1}}, Boxed -> False, Lighting -> None";
    let planes = [
      (
        "{-10^8, 0, 0}",
        "{{0, -1, -1}, {0, 1, -1}, {0, 1, 1}, {0, -1, 1}}",
      ),
      (
        "{0, 10^7, 0}",
        "{{-1, 0, -1}, {1, 0, -1}, {1, 0, 1}, {-1, 0, 1}}",
      ),
      (
        "{0, 0, -10^9}",
        "{{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}}",
      ),
    ];
    for (center, square) in planes {
      let sphere = svg(&format!(
        "Graphics3D[{{EdgeForm[], Sphere[{center}, Norm[{center}]]}}, {opts}]"
      ));
      let plane = svg(&format!(
        "Graphics3D[{{EdgeForm[], Polygon[{square}]}}, {opts}]"
      ));
      let (got, want) = (extent(&sphere), extent(&plane));
      for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 2.0, "{center}: {got:?} vs {want:?}");
      }
    }
  }

  // The facets of a smooth solid drawn without edges have only internal
  // cuts. Their fills met edge to edge, so at a low resolution the
  // anti-aliased cuts let what lies behind show through as a lattice of
  // seams across the surface. Each fill now reaches a little into the
  // neighbors it shares a cut with, but never past the silhouette.
  #[test]
  fn smooth_solid_facets_overlap_across_shared_cuts() {
    for solid in ["Cylinder[]", "Cone[]", "Sphere[]"] {
      let opaque = polygon_points(&svg(&format!(
        "Graphics3D[{{EdgeForm[], {solid}}}, Boxed -> False]"
      )));
      // A widened edge adds two corners. Most facets share an edge with a
      // neighbor; those on the silhouette keep that edge where it is.
      let widened = opaque.iter().filter(|p| p.len() > 3).count();
      let rim = opaque
        .iter()
        .filter(|p| p.len() == 5 || p.len() == 7)
        .count();
      assert!(
        widened * 2 > opaque.len(),
        "{solid}: {widened}/{}",
        opaque.len()
      );
      assert!(rim > 0, "{solid}");
      // An opaque sphere is tessellated about the line of sight, so only
      // the other solids outline the same facets when nearly opaque.
      if solid == "Sphere[]" {
        continue;
      }
      // Nearly opaque facets are painted opaque inside a translucent
      // layer, widened across the cuts they share with neighbors in the
      // same layer, and outline the same solid.
      let plain_svg = svg(&format!(
        "Graphics3D[{{EdgeForm[], Opacity[0.999], {solid}}}, Boxed -> False]"
      ));
      assert!(plain_svg.contains("<g opacity=\"0.999\">"), "{solid}");
      let plain = polygon_points(&plain_svg);
      assert!(plain.iter().any(|p| p.len() > 3), "{solid}");
      let extent = |polys: &[Vec<(f64, f64)>]| {
        let pts = polys.iter().flatten();
        let xs = pts.clone().map(|p| p.0);
        let ys = pts.map(|p| p.1);
        [
          xs.clone().fold(f64::MAX, f64::min),
          xs.fold(f64::MIN, f64::max),
          ys.clone().fold(f64::MAX, f64::min),
          ys.fold(f64::MIN, f64::max),
        ]
      };
      // Each band reaches into the neighboring facet only.
      let (a, b) = (extent(&opaque), extent(&plain));
      for k in 0..4 {
        assert!((a[k] - b[k]).abs() <= 0.11, "{solid}: {a:?} vs {b:?}");
      }
    }
  }

  /// The `stroke-width` values of the black `<line>` pieces of an SVG.
  fn black_line_widths(svg: &str) -> Vec<f64> {
    svg
      .lines()
      .filter(|l| {
        (l.starts_with("<line") || l.starts_with("<polyline"))
          && l.contains("stroke=\"rgb(0,0,0)\"")
      })
      .filter_map(|l| {
        l.split("stroke-width=\"")
          .nth(1)
          .and_then(|s| s.split('"').next())
          .and_then(|w| w.parse::<f64>().ok())
      })
      .collect()
  }

  // A 3D line with no thickness directive is a hairline, while an explicit
  // thickness still sets its width.
  #[test]
  fn default_line_is_a_hairline() {
    let widths = black_line_widths(&svg(
      "Graphics3D[{Black, Line[{{0, 0, 0}, {1, 1, 1}}]}, Boxed -> False]",
    ));
    assert!(
      !widths.is_empty() && widths.iter().all(|w| *w == 0.5),
      "{widths:?}"
    );
    let widths = black_line_widths(&svg(
      "Graphics3D[{Black, AbsoluteThickness[3], \
       Line[{{0, 0, 0}, {1, 1, 1}}]}, Boxed -> False]",
    ));
    assert!(
      !widths.is_empty() && widths.iter().all(|w| *w == 3.0),
      "{widths:?}"
    );
  }
}

mod plot3d_options {
  use super::*;

  fn lines_with(svg: &str, stroke: &str) -> usize {
    svg
      .lines()
      .filter(|l| l.starts_with("<line ") && l.contains(stroke))
      .count()
  }

  // The surface's edges are outlined in black by default (`BoundaryStyle
  // -> GrayLevel[0]`); `BoundaryStyle` restyles or removes the outline.
  #[test]
  fn boundary_style() {
    let plain = svg("Plot3D[x y, {x, -1, 1}, {y, -1, 1}, Mesh -> None]");
    assert!(
      lines_with(&plain, "stroke=\"rgb(0,0,0)\"") >= 100,
      "{plain}"
    );
    let red = svg(
      "Plot3D[x y, {x, -1, 1}, {y, -1, 1}, Mesh -> None, \
       BoundaryStyle -> Directive[Thick, Red]]",
    );
    assert!(lines_with(&red, "stroke=\"rgb(255,0,0)\"") >= 100);
    let none = svg(
      "Plot3D[x y, {x, -1, 1}, {y, -1, 1}, Mesh -> None, \
       BoundaryStyle -> None]",
    );
    assert_eq!(lines_with(&none, "stroke=\"rgb(0,0,0)\""), 0);
  }

  /// The vertical extent of a `Plot3D` from `AbsoluteOptions`.
  fn z_range(code: &str) -> (f64, f64) {
    let out = interpret(&format!(
      "Last[PlotRange /. AbsoluteOptions[{code}, PlotRange]]"
    ))
    .unwrap();
    let inner = out.trim_matches(|c| c == '{' || c == '}');
    let mut parts = inner.split(',').map(|p| {
      let p = p.trim();
      match p.split_once("*^") {
        Some((m, e)) => {
          m.parse::<f64>().unwrap() * 10f64.powi(e.parse::<i32>().unwrap())
        }
        None => p.parse::<f64>().unwrap(),
      }
    });
    (parts.next().unwrap(), parts.next().unwrap())
  }

  // The automatic vertical range clips outlying heights off, as WL's
  // does: a pole or a jump to a far value along one edge of the domain
  // leaves the box spanning the bulk of the surface.
  #[test]
  fn automatic_z_range_clips_outliers() {
    let (lo, hi) = z_range("Plot3D[1/(x^2 + y^2), {x, -1, 1}, {y, -1, 1}]");
    assert_eq!(lo, 0.5);
    assert!(hi > 5.0 && hi < 20.0, "{hi}");
    // A cliff along the far edge (y > 0.98) is dropped from the range.
    let (lo, hi) =
      z_range("Plot3D[If[y > 0.98, -10, x + y], {x, 0, 1}, {y, 0, 1}]");
    assert!(lo > -2.0 && lo < 0.0, "{lo}");
    // The samples on the cliff's edge are left out, so the surface runs
    // on to it from below (`Exclusions -> Automatic`).
    assert!((hi - 1.98).abs() < 1e-5, "{hi}");
  }

  // `PlotRange -> All`, also in the vertical slot of a three-axis spec,
  // keeps every sampled height; a smooth surface keeps its whole extent.
  #[test]
  fn z_range_all_keeps_outliers() {
    for opt in ["PlotRange -> All", "PlotRange -> {Full, Full, All}"] {
      let (lo, hi) = z_range(&format!(
        "Plot3D[1/(x^2 + y^2), {{x, -1, 1}}, {{y, -1, 1}}, {opt}]"
      ));
      assert_eq!(lo, 0.5);
      assert!(hi > 600.0, "{opt}: {hi}");
    }
    let (lo, hi) = z_range("Plot3D[x y, {x, -1, 1}, {y, -1, 1}]");
    assert_eq!((lo, hi), (-1.0, 1.0));
  }

  // Regression: the `Graphics3D` a `Plot3D` returns kept the whole sampled
  // surface though a `RegionFunction` had cut it, so `Show` of the plot drew
  // the excluded part too. Its points now stay in the region, and the cells
  // along the region's edge are clipped to it as in the standalone render.
  #[test]
  fn region_function_cuts_the_returned_surface() {
    clear_state();
    let plot = "p = Plot3D[4 - x - y, {x, 0, 4}, {y, 0, 4}, \
       PlotRange -> {0, 4}, RegionFunction -> Function[{x, y, z}, z > 0], \
       Mesh -> None]; pts = Flatten[Cases[p, GraphicsComplex[v_, ___] :> v, \
       Infinity], 1];";
    assert_eq!(
      interpret(&format!(
        "{plot} {{Max[pts[[All, 1]] + pts[[All, 2]]] <= 4 + 10^-9, \
         Max[pts[[All, 1]] + pts[[All, 2]]] > 3.99, \
         Min[pts[[All, 1]]] == 0., Min[pts[[All, 2]]] == 0.}}"
      ))
      .unwrap(),
      "{True, True, True, True}"
    );
    // Shown alone, the plot keeps the same cut.
    assert_eq!(
      interpret(
        "pts2 = Flatten[Cases[Show[p], GraphicsComplex[v_, ___] :> v, \
         Infinity], 1]; Max[pts2[[All, 1]] + pts2[[All, 2]]] <= 4 + 10^-9"
      )
      .unwrap(),
      "True"
    );
  }

  // `Mesh -> n` draws n lines per direction, in the `MeshStyle`.
  #[test]
  fn mesh_count_and_style() {
    let s = svg(
      "Plot3D[Cos[x] Sin[y], {x, -Pi, Pi}, {y, -Pi, Pi}, Mesh -> 5, \
       MeshStyle -> Red, BoundaryStyle -> None]",
    );
    let red = lines_with(&s, "stroke=\"rgb(255,0,0)\"");
    // Ten lines, each crossing the 50 grid cells in about 50 pieces.
    assert!((400..=1200).contains(&red), "{red}");
    assert_eq!(lines_with(&s, "stroke=\"#000000a0\""), 0);
  }

  // `MeshShading` paints the patches between the mesh lines.
  #[test]
  fn mesh_shading_checkerboard() {
    let s = svg(
      "Plot3D[x y, {x, -1, 1}, {y, -1, 1}, Mesh -> 4, \
       MeshShading -> {{Red, Yellow}, {Yellow, Red}}]",
    );
    let colors = fills(&s);
    let reddish = colors.iter().any(|c| {
      let v: Vec<u8> = c
        .split(',')
        .map(|x| x.trim().parse::<u8>().unwrap())
        .collect();
      v[0] > 150 && v[1] < 60
    });
    let yellowish = colors.iter().any(|c| {
      let v: Vec<u8> = c
        .split(',')
        .map(|x| x.trim().parse::<u8>().unwrap())
        .collect();
      v[0] > 150 && v[1] > 150 && v[2] < 60
    });
    assert!(reddish && yellowish, "{colors:?}");
  }

  // `RegionFunction` keeps only the part of the surface it accepts, and
  // the vertical range is that of what remains.
  #[test]
  fn region_function_cuts_the_surface() {
    let s = svg(
      "Plot3D[x^2 + y^2, {x, -2, 2}, {y, -2, 2}, \
       RegionFunction -> (#1^2 + #2^2 <= 4 &)]",
    );
    assert!(s.contains(">4</text>") && !s.contains(">8</text>"), "{s}");
  }

  // A constant `RegionFunction -> True` (e.g. a checkbox variable that
  // toggles between `True` and a cut function) keeps the whole surface,
  // like the default `True &`, and a constant `False` drops all of it.
  #[test]
  fn constant_region_function_keeps_or_drops_the_whole_surface() {
    let plain = svg("Plot3D[x y, {x, -1, 1}, {y, -1, 1}, PlotPoints -> 10]");
    let kept = svg(
      "Plot3D[x y, {x, -1, 1}, {y, -1, 1}, PlotPoints -> 10, \
       RegionFunction -> True]",
    );
    assert_eq!(kept, plain);
    assert!(kept.matches("<polygon").count() > 100);
    let dropped = svg(
      "Plot3D[x y, {x, -1, 1}, {y, -1, 1}, PlotPoints -> 10, \
       RegionFunction -> False]",
    );
    assert_eq!(dropped.matches("<polygon").count(), 0);
    let surface = svg(
      "ParametricPlot3D[{Cos[u], Sin[u], v}, {u, 0, 2 Pi}, {v, 0, 1}, \
       PlotPoints -> 10, RegionFunction -> True]",
    );
    assert_eq!(
      surface,
      svg(
        "ParametricPlot3D[{Cos[u], Sin[u], v}, {u, 0, 2 Pi}, {v, 0, 1}, \
         PlotPoints -> 10]"
      )
    );
  }

  #[test]
  fn constant_true_region_function_leaves_2d_plots_unchanged() {
    for (plain, with_region) in [
      (
        "ContourPlot[x y, {x, -1, 1}, {y, -1, 1}]",
        "ContourPlot[x y, {x, -1, 1}, {y, -1, 1}, RegionFunction -> True]",
      ),
      (
        "DensityPlot[x y, {x, -1, 1}, {y, -1, 1}, PlotPoints -> 10]",
        "DensityPlot[x y, {x, -1, 1}, {y, -1, 1}, PlotPoints -> 10, \
         RegionFunction -> True]",
      ),
      (
        "Plot[Sin[x], {x, 0, 3}]",
        "Plot[Sin[x], {x, 0, 3}, RegionFunction -> True]",
      ),
    ] {
      assert_eq!(svg(with_region), svg(plain), "{with_region}");
    }
  }

  #[test]
  fn mesh_functions_draw_their_contours() {
    let rings = svg(
      "Plot3D[Exp[-(x^2 + y^2)], {x, -2, 2}, {y, -2, 2}, \
       MeshFunctions -> {#1^2 + #2^2 &}, Mesh -> 6, BoundaryStyle -> None]",
    );
    let grid = svg(
      "Plot3D[Exp[-(x^2 + y^2)], {x, -2, 2}, {y, -2, 2}, Mesh -> 6, \
       BoundaryStyle -> None]",
    );
    assert_ne!(rings, grid);
    assert!(lines_with(&rings, "stroke=\"#000000a0\"") > 100);
  }

  #[test]
  fn filling_hangs_a_wall_to_the_bottom() {
    let s = svg("Plot3D[Sin[x y], {x, 0, 3}, {y, 0, 3}, Filling -> Bottom]");
    assert!(s.contains("fill=\"rgb(178,178,178)\""), "{s}");
    let s = svg("Plot3D[Sin[x y], {x, 0, 3}, {y, 0, 3}]");
    assert!(!s.contains("fill=\"rgb(178,178,178)\""));
  }

  // A numeric filling level outside the surface's own values widens the
  // automatic vertical range so the wall reaches it.
  #[test]
  fn filling_level_below_the_surface_extends_the_range() {
    clear_state();
    let out = interpret(
      "Cases[Plot3D[x^2, {x, -1, 1}, {y, -1, 1}, Mesh -> None, \
       Filling -> -3], Polygon[q_?(ArrayDepth[#] == 3 &)] :> \
       Min[q[[All, All, 3]]], Infinity]",
    )
    .unwrap();
    assert_eq!(out, "{-3.}");
  }

  // `FillingStyle` colors the wall, which travels into `Show` with the
  // surface as polygons in data coordinates.
  #[test]
  fn filling_style_colors_the_wall_and_survives_show() {
    clear_state();
    let out = interpret(
      "Cases[Plot3D[y, {x, 0, 1}, {y, 0, 1}, Filling -> Bottom, \
       FillingStyle -> Red], {EdgeForm[], c_RGBColor, Polygon[_]} :> c, \
       Infinity]",
    )
    .unwrap();
    assert_eq!(out, "{RGBColor[1., 0., 0.]}");
    let red = svg(
      "Plot3D[y, {x, 0, 1}, {y, 0, 1}, Filling -> Bottom, \
       FillingStyle -> Red]",
    );
    assert!(!red.contains("fill=\"rgb(178,178,178)\""));
    // The lit wall is red-dominated.
    assert!(fills(&red).iter().any(|c| {
      let v: Vec<u32> = c.split(',').filter_map(|x| x.parse().ok()).collect();
      v.len() == 3 && v[0] > 150 && v[1] < 100 && v[2] < 100
    }));
    let shown = svg(
      "Show[Plot3D[y, {x, 0, 1}, {y, 0, 1}, Filling -> Bottom], \
       Graphics3D[Sphere[{0, 0, 0}, 0.1]]]",
    );
    assert!(
      polygon_count(&shown)
        > polygon_count(&svg(
          "Show[Plot3D[y, {x, 0, 1}, {y, 0, 1}], \
       Graphics3D[Sphere[{0, 0, 0}, 0.1]]]"
        ))
    );
  }

  #[test]
  fn plot_legends_expressions() {
    let s = svg(
      "Plot3D[{x + y, x - y}, {x, -1, 1}, {y, -1, 1}, \
       PlotLegends -> \"Expressions\"]",
    );
    assert!(
      s.contains(">x + y</text>") && s.contains(">x - y</text>"),
      "{s}"
    );
  }
}

mod plot3d_family {
  use super::*;

  // `PlotStyle -> Thick` thickens a space curve without dropping its
  // default color (the first plot color, not black).
  #[test]
  fn thick_space_curve_keeps_its_color() {
    let s = svg(
      "ParametricPlot3D[{Cos[t], Sin[t], t/4}, {t, 0, 6 Pi}, \
       PlotStyle -> Thick]",
    );
    assert!(!s.contains("stroke=\"black\""), "{s}");
    assert!(!s.contains("stroke=\"rgb(0,0,0)\""));
  }

  // Scattered `{x, y, z}` points are triangulated, not read as a height
  // matrix of their coordinates: the axes span the points' x and y.
  #[test]
  fn list_plot3d_scattered_points() {
    clear_state();
    let s = svg(
      "SeedRandom[1]; pts = RandomReal[{0, 3}, {80, 2}]; \
       ListPlot3D[Map[Append[#, Sin[#[[1]] #[[2]]]] &, pts]]",
    );
    assert!(polygon_count(&s) > 500, "{s}");
    assert!(!s.contains(">80</text>") && !s.contains(">60</text>"));
  }

  // The surface `Show` re-renders covers the points' convex hull exactly:
  // grid cells its slanted edge cuts through are clipped to it rather than
  // dropped, so the edge does not step along the sampling grid.
  #[test]
  fn list_plot3d_scattered_surface_fills_its_hull() {
    clear_state();
    let area = |pts: &str| {
      interpret(&format!(
        "p = ListPlot3D[{pts}, Mesh -> None]; c = p[[1]]; \
         Round[Total[Area[Polygon[c[[1, #, ;; 2]]]] & /@ \
         Cases[c, Polygon[i_] :> i, Infinity]], 10^-6]"
      ))
      .unwrap()
    };
    assert_eq!(area("{{0, 0, 1}, {1, 0, 1}, {1, 1, 2}}"), "1/2");
    assert_eq!(
      area(
        "Flatten[Table[{x, y, x + y}, {x, 0.2, 2.4, 0.2}, \
         {y, x + 0.2, 2.6, 0.2}], 1]"
      ),
      "121/50"
    );
  }

  // `ListPointPlot3D` with `Filling` draws a stem from each point to the
  // filling level, and the plot's range reaches down to it.
  #[test]
  fn list_point_plot3d_filling_stems() {
    clear_state();
    assert_eq!(
      interpret(
        "Cases[ListPointPlot3D[{{1, 2, 5}, {2, 1, 3}}, Filling -> Axis], \
         Line[l_] :> l, Infinity]"
      )
      .unwrap(),
      "{{{{1., 2., 5.}, {1., 2., 0.}}, {{2., 1., 3.}, {2., 1., 0.}}}}"
    );
    assert_eq!(
      interpret(
        "Cases[ListPointPlot3D[{{1, 2, 5}, {2, 1, 3}}, Filling -> Bottom], \
         Line[l_] :> l, Infinity]"
      )
      .unwrap(),
      "{{{{1., 2., 5.}, {1., 2., 3.}}, {{2., 1., 3.}, {2., 1., 3.}}}}"
    );
    assert_eq!(
      interpret("Cases[ListPointPlot3D[{{1, 2, 5}}], _Line, Infinity]")
        .unwrap(),
      "{}"
    );
    // The stems take the dataset's color at half opacity, and the filling
    // options are not passed on to the graphic.
    assert_eq!(
      interpret(
        "p = ListPointPlot3D[{{1, 2, 5}}, Filling -> 1, PlotStyle -> Red]; \
         {Cases[p, {o_Opacity, ___, Red, _Line} :> o, Infinity], \
         FreeQ[Options[p], Filling]}"
      )
      .unwrap(),
      "{{Opacity[0.5]}, True}"
    );
    let s = svg("ListPointPlot3D[{{1, 2, 5}, {2, 1, 3}}, Filling -> Axis]");
    assert!(s.contains("<line") || s.contains("<polyline"), "{s}");
  }

  // A parametric surface carries the default mesh of constant-u and
  // constant-v lines.
  #[test]
  fn parametric_surface_has_a_mesh() {
    let torus = "ParametricPlot3D[{(2 + Cos[v]) Cos[u], (2 + Cos[v]) Sin[u], \
                 Sin[v]}, {u, 0, 2 Pi}, {v, 0, 2 Pi}";
    let meshed = svg(&format!("{torus}]"));
    let bare = svg(&format!("{torus}, Mesh -> None]"));
    let count = |s: &str| s.matches("stroke=\"#000000a0\"").count();
    assert!(count(&meshed) > 200, "{}", count(&meshed));
    assert_eq!(count(&bare), 0);
  }

  // The symbolic result carries the same mesh the plot draws (15 lines of
  // each parameter by default, `n` with `Mesh -> n`, plus the edges), so a
  // `Show` of the plot keeps it.
  #[test]
  fn parametric_surface_result_carries_its_mesh() {
    let surface = "ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 2}";
    let lines = |opts: &str| {
      interpret(&format!(
        "Map[Length, Cases[{surface}{opts}], Line[l_] :> l, Infinity]]"
      ))
      .unwrap()
    };
    assert_eq!(lines(""), "{34}");
    assert_eq!(lines(", Mesh -> 3"), "{10}");
    assert_eq!(lines(", Mesh -> {2, 4}"), "{10}");
    assert_eq!(lines(", Mesh -> None"), "{}");
    assert_eq!(lines(", MeshStyle -> None"), "{}");
  }

  // `Mesh -> {{u1, ...}, {v1, ...}}` draws the parameter lines at those
  // values (plus the edges), dropping values outside the ranges, and the
  // value may be computed.
  #[test]
  fn parametric_surface_mesh_at_explicit_parameter_values() {
    let surface = "ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 2}";
    // The constant first and second coordinates of the mesh lines.
    let levels = |mesh: &str| {
      interpret(&format!(
        "With[{{g = {surface}, Mesh -> {mesh}]}}, \
           With[{{pts = First[Cases[g, GraphicsComplex[p_, ___] :> p, \
             Infinity]], ls = Cases[g, Line[l_] :> l, Infinity][[1]]}}, \
           Table[Union[Flatten[Select[Map[Union[Chop[pts[[#, a]] & /@ #]] &, \
             ls], Length[#] == 1 &]]], {{a, 2}}]]]"
      ))
      .unwrap()
    };
    assert_eq!(
      levels("{{1/2}, {1/4, 3/4}}"),
      "{{0, 0.5, 1.}, {0, 0.25, 0.75, 2.}}"
    );
    assert_eq!(
      levels("{Range[-2, 2]/2, Range[0, 4]/2}"),
      "{{0, 0.5, 1.}, {0, 0.5, 1., 1.5, 2.}}"
    );
    // A count and explicit values can be mixed.
    assert_eq!(levels("{1, {1}}"), "{{0, 0.5, 1.}, {0, 1., 2.}}");
  }

  #[test]
  fn show_of_parametric_surface_keeps_its_mesh() {
    let surface = "ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 2}";
    let mesh_lines = |s: &str| {
      s.split("<line ")
        .skip(1)
        .filter(|rest| {
          let tag = &rest[..rest.find('>').unwrap()];
          tag.contains("stroke=\"rgb(0,0,0)\"") && tag.contains("opacity=")
        })
        .count()
    };
    let meshed = svg(&format!("Show[{surface}], ViewPoint -> {{0, -2, 1}}]"));
    let bare = svg(&format!(
      "Show[{surface}, Mesh -> None], ViewPoint -> {{0, -2, 1}}]"
    ));
    assert!(mesh_lines(&meshed) > 200, "{}", mesh_lines(&meshed));
    assert_eq!(mesh_lines(&bare), 0);
  }

  // Like wolframscript, the result pins its range to the sampled surface's
  // extent; an explicit `PlotRange` is kept, spelled out per axis (a single
  // pair is the vertical range, recorded for every axis).
  #[test]
  fn parametric_surface_result_pins_its_plot_range() {
    assert_eq!(
      interpret(
        "PlotRange /. Options[ParametricPlot3D[{u, v, u v}, {u, 0, 1}, \
         {v, 0, 2}]]"
      )
      .unwrap(),
      "{{0., 1.}, {0., 2.}, {0., 2.}}"
    );
    assert_eq!(
      interpret(
        "PlotRange /. Options[ParametricPlot3D[{u, v, u v}, {u, 0, 1}, \
         {v, 0, 2}, PlotRange -> {0, 1}]]"
      )
      .unwrap(),
      "{{0, 1}, {0, 1}, {0, 1}}"
    );
  }
}

mod level_surfaces {
  use super::*;

  // Each contour level takes the next theme color (orange, blue, green),
  // as in wolframscript.
  #[test]
  fn contour_levels_take_theme_colors() {
    let one = fills(&svg(
      "ContourPlot3D[x^2 + y^2 + z^2, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, \
       Contours -> {0.5}, Mesh -> None]",
    ));
    let three = fills(&svg(
      "ContourPlot3D[x^2 + y^2 + z^2, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, \
       Contours -> {0.2, 0.5, 0.9}, Mesh -> None]",
    ));
    // Blue appears only among several levels.
    let bluish = |set: &std::collections::BTreeSet<String>| {
      set.iter().any(|c| {
        let v: Vec<u8> = c
          .split(',')
          .map(|x| x.trim().parse::<u8>().unwrap())
          .collect();
        u16::from(v[2]) > u16::from(v[0]) + 40
      })
    };
    assert!(!bluish(&one) && bluish(&three));
  }

  // A region of inequalities is drawn as a smooth surface, closed where it
  // meets the box, instead of a staircase of voxels.
  #[test]
  fn region_plot3d_is_a_smooth_surface() {
    let s = svg(
      "RegionPlot3D[x^2 + y^2 + z^2 < 1 && (x - 0.8)^2 + y^2 + z^2 < 1, \
       {x, -1, 2}, {y, -1, 1}, {z, -1, 1}]",
    );
    assert!(polygon_count(&s) > 500, "{s}");
    // BoxRatios {1, 1, 1}: as tall as a cube's projection.
    let (w, h) = size(&s);
    assert!(h / w > 1.0, "{w} x {h}");
  }

  // The faces of the box meet the region's curved surface at a sharp
  // edge: a face keeps its own flat normal right up to that edge instead
  // of sharing averaged normals with the curved surface (which lit the
  // face's cells next to the edge like the curve, in a staircase).
  #[test]
  fn region_plot3d_box_faces_keep_their_own_normals() {
    clear_state();
    assert_eq!(
      interpret(
        "r = RegionPlot3D[x + z < 1, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}, \
         Mesh -> None][[1]]; pts = r[[1]]; \
         ns = VertexNormals /. Rest[Rest[List @@ r]]; \
         front = Flatten[Position[pts[[All, 2]], 0.]]; \
         {Length[front] > 0, \
         Union[Round[Abs[ns[[front]]], 0.01]] === \
         {{0., 0., 1.}, {0., 1., 0.}, {0.71, 0., 0.71}, {1., 0., 0.}}}"
      )
      .unwrap(),
      "{True, True}"
    );
    // A point where a face meets the curved surface is listed once for
    // each, so the two do not share a normal.
    assert_eq!(
      interpret(
        "pts = RegionPlot3D[x^2 y^2 z < 0.6, {x, 0, 1}, {y, -1, 0}, \
         {z, 0, 1}, Mesh -> None][[1, 1]]; \
         Length[pts] > Length[Union[pts]]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn region_plot3d_keeps_its_axes_labels() {
    let s = svg(
      "RegionPlot3D[x^2 + y^2 < 1, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, \
       AxesLabel -> {\"alpha\", \"beta\", \"gamma\"}]",
    );
    assert!(s.contains("alpha") && s.contains("gamma"));
  }

  #[test]
  fn region_signed_field_shapes() {
    clear_state();
    // The region is closed at the box faces: a cylinder cut by the box
    // has flat caps facing up.
    let s =
      svg("RegionPlot3D[x^2 + y^2 < 1, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}]");
    assert!(polygon_count(&s) > 500);
  }
}

mod fields_and_graphs {
  use super::*;

  // Solid arrows (a shaft and a head) centered on the cells of an n³ grid,
  // colored along "WL12DefaultVectorGradient", in a 1 x 1 x 1 box.
  #[test]
  fn vector_plot3d_draws_solid_arrows() {
    clear_state();
    assert_eq!(
      interpret(
        "g = VectorPlot3D[{-y, x, z}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, \
         VectorPoints -> 4]; {Length[Cases[g, Arrow[_Tube], Infinity]] == Length[Cases[g, _Arrow, Infinity]], \
         BoxRatios /. Options[g]}"
      )
      .unwrap(),
      "{True, {1, 1, 1}}"
    );
    let s = svg(
      "VectorPlot3D[{-y, x, z}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, \
       VectorPoints -> 4]",
    );
    assert!(polygon_count(&s) > 64 * 10, "{s}");
  }

  // `VectorStyle` restyles the solid arrows instead of switching to flat
  // line arrows: its color replaces the magnitude gradient and its
  // `Arrowheads` follows the automatic head size, so it wins. Regression: a
  // styled field fell back to line arrows sampled on the box edges, whose
  // short shafts hid behind their heads.
  #[test]
  fn vector_plot3d_style_restyles_solid_arrows() {
    clear_state();
    assert_eq!(
      interpret(
        "g = VectorPlot3D[{-y, x, 1}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, \
         VectorPoints -> 3, VectorStyle -> {Darker[Green], \
         Arrowheads[Medium]}]; \
         {Length[Cases[g, Arrow[_Tube], Infinity]], \
         Union[Cases[g, {c_, Arrowheads[Medium], Arrow[_Tube]} :> c, \
         Infinity]]}"
      )
      .unwrap(),
      "{27, {RGBColor[0, 2/3, 0]}}"
    );
    assert_eq!(
      interpret(
        "g = VectorPlot3D[{-y, x, z}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, \
         VectorPoints -> 2, VectorStyle -> Red]; \
         {Length[Cases[g, Arrow[_Tube], Infinity]], \
         Union[Cases[g, {c_, Arrow[_]} :> c, Infinity]]}"
      )
      .unwrap(),
      "{8, {RGBColor[1, 0, 0]}}"
    );
    let s = svg(
      "VectorPlot3D[{-y, x, 1}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, \
       VectorPoints -> 3, VectorStyle -> Red]",
    );
    assert!(polygon_count(&s) > 27 * 10, "{s}");
  }

  // The longest streamlines end in the gradient's orange, the slowest in
  // its dark blue.
  #[test]
  fn stream_plot3d_uses_the_vector_gradient() {
    clear_state();
    assert_eq!(
      interpret(
        "c = Join @@ Cases[StreamPlot3D[{-y, x, 0.2}, {x, -1, 1}, \
         {y, -1, 1}, {z, -1, 1}, StreamPoints -> 10], \
         Line[_, VertexColors -> v_] :> v, Infinity]; \
         c = (If[ListQ[#], RGBColor @@ #, ColorConvert[#, \"RGB\"]] &) /@ c; \
         {MemberQ[c, RGBColor[r_, g_, b_] /; b > 0.6 && r < 0.1], \
         MemberQ[c, RGBColor[r_, g_, b_] /; r > 0.95 && b < 0.1]}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  // A `Graph` is laid out in space: spheres for the vertices and tubes for
  // the edges, without a box.
  #[test]
  fn graph_plot3d_of_a_graph() {
    let s = svg("GraphPlot3D[HypercubeGraph[3]]");
    assert!(polygon_count(&s) > 1000, "{s}");
    let boxed = svg("GraphPlot3D[HypercubeGraph[3], Boxed -> True]");
    assert_ne!(s, boxed);
  }

  // A `Text` inside a `GraphicsComplex` is anchored at the indexed point.
  #[test]
  fn graphics_complex_text_by_index() {
    let s = svg(
      "Graphics3D[GraphicsComplex[{{0, 0, 0}, {1, 1, 1}}, \
       {Sphere[1, 0.1], Text[\"Qz\", 2]}]]",
    );
    assert!(s.contains(">Qz<"), "{s}");
  }

  // `Cuboid[i]` and `Cuboid[i, j]` inside a `GraphicsComplex` take their
  // corners from the indexed points, so each index gives its own box,
  // drawn exactly like the explicit-coordinate cuboids.
  #[test]
  fn graphics_complex_cuboid_by_index() {
    let pts = "{{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {0, 1, 0}, {3, 1, 1}}";
    let indexed = svg(&format!(
      "Graphics3D[GraphicsComplex[{pts}, {{Green, Cuboid /@ {{1, 2, 4}}}}]]"
    ));
    let explicit = svg(
      "Graphics3D[{Green, Cuboid[{0, 0, 0}], Cuboid[{1, 0, 0}], \
       Cuboid[{0, 1, 0}]}]",
    );
    assert_eq!(indexed, explicit);
    let span =
      svg(&format!("Graphics3D[GraphicsComplex[{pts}, Cuboid[2, 5]]]"));
    assert_eq!(span, svg("Graphics3D[Cuboid[{1, 0, 0}, {3, 1, 1}]]"));
  }

  // The primitives of a `GraphicsComplex` may be wrapped in `Dynamic`, as a
  // `Manipulate` redraw does.
  #[test]
  fn graphics_complex_cuboid_by_index_in_dynamic() {
    let pts = "{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}";
    let s = svg(&format!(
      "Graphics3D[GraphicsComplex[{pts}, Dynamic[{{Red, Cuboid /@ {{1, 3}}}}]]]"
    ));
    assert_eq!(
      s,
      svg("Graphics3D[{Red, Cuboid[{0, 0, 0}], Cuboid[{0, 1, 0}]}]")
    );
  }

  #[test]
  fn list_plot3d_mesh_style() {
    let s = svg(
      "ListPlot3D[Table[Cos[i/2] Sin[j/2], {i, 0, 10}, {j, 0, 10}], \
       Mesh -> All, MeshStyle -> Blue]",
    );
    assert!(s.matches("stroke=\"rgb(0,0,255)\"").count() > 100, "{s}");
  }
}

mod arrows_and_box {
  use super::*;

  // `Opacity` fades a `Text` label in a 3-D scene; `Opacity[0]` hides it.
  #[test]
  fn opacity_applies_to_text_labels() {
    let shown = svg("Graphics3D[{Text[\"Qz\", {0, 0, 0}], Sphere[]}]");
    assert!(shown.contains(">Qz<"));
    let hidden =
      svg("Graphics3D[{Opacity[0], Text[\"Qz\", {0, 0, 0}], Sphere[]}]");
    assert!(!hidden.contains(">Qz<"));
    let faded = svg("Graphics3D[{Opacity[0.3], Text[\"Qz\", {0, 0, 0}]}]");
    assert!(faded.contains("opacity=\"0.3\">Qz<"), "{faded}");
  }

  /// The `y` of the `<text>` element holding `label`.
  fn text_label_y(svg: &str, label: &str) -> f64 {
    let line = svg
      .lines()
      .find(|l| l.starts_with("<text") && l.contains(&format!(">{label}<")))
      .unwrap_or_else(|| panic!("no label {label}: {svg}"));
    let start = line.find(" y=\"").unwrap() + " y=\"".len();
    let end = start + line[start..].find('"').unwrap();
    line[start..end].parse().unwrap()
  }

  /// A label's box is one em tall and centered on its line, so pinning it
  /// by its top or by its bottom edge moves it half an em either way. It
  /// used to be taken as a 1.2 em box about the x-height's middle, which
  /// set a label pinned by its bottom edge too far above its point.
  #[test]
  fn text_offset_pins_an_edge_of_a_one_em_box() {
    for size in [12.0, 30.0] {
      let s = svg(&format!(
        "Graphics3D[{{Style[{{Text[\"Qc\", {{0, 0, 0}}], \
         Text[\"Qt\", {{0, 0, 0}}, {{0, 1}}], \
         Text[\"Qb\", {{0, 0, 0}}, {{0, -1}}]}}, FontSize -> {size}]}}]"
      ));
      let center = text_label_y(&s, "Qc");
      assert!((text_label_y(&s, "Qt") - center - size / 2.0).abs() < 0.11);
      assert!((center - text_label_y(&s, "Qb") - size / 2.0).abs() < 0.11);
      assert!(s.contains("dominant-baseline=\"central\""), "{s}");
    }
  }

  /// Each further line of a label adds a line pitch to its box.
  #[test]
  fn multi_line_text_offset_spans_the_block_of_lines() {
    let s = svg(
      "Graphics3D[{Text[\"Qc\\nRc\", {0, 0, 0}], \
       Text[\"Qt\\nRt\", {0, 0, 0}, {0, 1}]}]",
    );
    let block_y = |first: &str| {
      let line = s
        .lines()
        .find(|l| l.starts_with("<text") && l.contains(first))
        .unwrap_or_else(|| panic!("no label {first}: {s}"));
      let start = line.find(" y=\"").unwrap() + " y=\"".len();
      let end = start + line[start..].find('"').unwrap();
      line[start..end].parse::<f64>().unwrap()
    };
    // Two 12-point lines a 1.2 em pitch apart: a 26.4-point block.
    assert!((block_y("Qt") - block_y("Qc") - 13.2).abs() < 0.11, "{s}");
  }

  /// The arrowhead `<polygon>`s of a scene: the filled, unstroked ones
  /// (faces are stroked with a hairline), each with its point list.
  fn head_polygons(svg: &str) -> Vec<&str> {
    svg
      .lines()
      .filter(|l| l.starts_with("<polygon points=\"") && !l.contains("stroke"))
      .map(|l| l["<polygon points=\"".len()..].split('"').next().unwrap())
      .collect()
  }

  /// The area of the first filled arrowhead `<polygon>`, by the shoelace
  /// formula.
  fn head_area(svg: &str) -> f64 {
    let pts = head_polygons(svg)[0];
    let p: Vec<(f64, f64)> = pts
      .split('"')
      .next()
      .unwrap()
      .split(' ')
      .map(|xy| {
        let mut it = xy.split(',').map(|v| v.parse::<f64>().unwrap());
        (it.next().unwrap(), it.next().unwrap())
      })
      .collect();
    let n = p.len();
    (0..n)
      .map(|i| {
        let (a, b) = (p[i], p[(i + 1) % n]);
        a.0 * b.1 - b.0 * a.1
      })
      .sum::<f64>()
      .abs()
      / 2.0
  }

  // `Arrowheads[s]` sizes the heads of 3D arrows as a fraction of the
  // diagonal of the scene's box; the default is a twentieth.
  #[test]
  fn arrowheads_size_3d_arrow_heads() {
    let default = svg("Graphics3D[{Arrow[{{0, 0, 0}, {1, 0, 0}}]}]");
    let same =
      svg("Graphics3D[{Arrowheads[0.05], Arrow[{{0, 0, 0}, {1, 0, 0}}]}]");
    let large =
      svg("Graphics3D[{Arrowheads[0.15], Arrow[{{0, 0, 0}, {1, 0, 0}}]}]");
    assert!((head_area(&default) - head_area(&same)).abs() < 1.0);
    assert!(head_area(&large) > 6.0 * head_area(&default));
  }

  /// The first point of every arrowhead `<polygon>` (each head's outline
  /// starts at its tip).
  fn head_tips(svg: &str) -> Vec<(f64, f64)> {
    head_polygons(svg)
      .into_iter()
      .map(|pts| {
        let first = pts.split(' ').next().unwrap();
        let mut it = first.split(',').map(|v| v.parse::<f64>().unwrap());
        (it.next().unwrap(), it.next().unwrap())
      })
      .collect()
  }

  // `Arrowheads[{s1, s2, …}]` spreads its heads evenly from tail to tip, and
  // a negative size turns its head back along the arrow, so `{-s, s}` is a
  // double-headed 3D arrow sized like `Arrowheads[s]` (rather than one
  // default-size head at the tip).
  #[test]
  fn arrowheads_list_puts_heads_along_3d_arrow() {
    let arrow = |heads: &str| {
      svg(&format!(
        "Graphics3D[{{Arrowheads[{heads}], Arrow[{{{{0, 0, 0}}, {{0, 0, 1}}}}], \
         Point[{{{{-1, -1, -1}}, {{1, 1, 1}}}}]}}, Boxed -> False]"
      ))
    };
    let single = arrow("0.02");
    let double = arrow("{-0.02, 0.02}");
    assert_eq!(head_tips(&single).len(), 1);
    let tips = head_tips(&double);
    assert_eq!(tips.len(), 2, "{double}");
    // The heads keep the size the list gives them, not the default
    // (a twentieth).
    let default = head_area(&arrow("0.05"));
    assert!(head_area(&double) < 0.5 * default, "{double}");
    // One tip sits at the arrow's head end, the other at its tail end (the
    // z axis points up the picture, so the tail is lower on screen).
    let single_tip = head_tips(&single)[0];
    assert!(
      tips.iter().any(|t| (t.0 - single_tip.0).abs() < 0.2
        && (t.1 - single_tip.1).abs() < 0.2)
    );
    assert!(tips.iter().any(|t| t.1 > single_tip.1 + 20.0), "{tips:?}");
    // Three entries put the middle head halfway along.
    assert_eq!(head_tips(&arrow("{0.02, 0.02, 0.02}")).len(), 3);
  }

  // The head of a 3D line arrow is a cone sized by the scene, not a fixed
  // number of pixels, so it stays about as large on screen however big the
  // scene is.
  #[test]
  fn arrow3d_head_scales_with_the_scene() {
    let small = svg("Graphics3D[{Arrow[{{0, 0, 0}, {1, 0, 0}}]}]");
    let big = svg(
      "Graphics3D[{Arrow[{{0, 0, 0}, {1, 0, 0}}], \
       Point[{{-10, -10, -10}, {10, 10, 10}}]}]",
    );
    // A twentieth of the 1-unit scene is well over the old fixed 8-pixel
    // head (an area of 24).
    assert!(head_area(&small) > 60.0, "{}", head_area(&small));
    // In the 35-times larger scene the 1-unit arrow shrinks on screen but
    // its head (a twentieth of the scene) stays about as large.
    assert!(head_area(&big) > 0.3 * head_area(&small));
  }

  /// The screen points of the first filled arrowhead `<polygon>`.
  fn head_points(svg: &str) -> Vec<(f64, f64)> {
    head_polygons(svg)[0]
      .split(' ')
      .map(|xy| {
        let mut it = xy.split(',').map(|v| v.parse::<f64>().unwrap());
        (it.next().unwrap(), it.next().unwrap())
      })
      .collect()
  }

  // The head of a 3D line arrow is a cone, so it is foreshortened on an
  // arrow slanting toward the viewer: it keeps its width but not its
  // length. Regression: every head was drawn at its full side-on length,
  // so arrows running along the line of sight had heads about 1.5 times
  // as long as Wolfram's.
  #[test]
  fn arrow3d_head_is_foreshortened_along_the_line_of_sight() {
    // The default view point is {1.3, -2.4, 2}. Every arrow ends at the
    // same tip in the same box, so perspective enlarges each head alike.
    let scene = |tail: &str| {
      svg(&format!(
        "Graphics3D[{{Arrow[{{{tail}, {{0.791, 0.429, 0}}}}], \
         Point[{{{{-1.2, -1.2, -1.2}}, {{1.2, 1.2, 1.2}}}}]}}]"
      ))
    };
    // Square to the line of sight, and 30° off it (pointing toward the
    // viewer).
    let side_on = head_points(&scene("{0, 0, 0}"));
    let slanted = head_points(&scene("{0.097, 0.766, -0.46}"));
    // The length from the tip to the notch at the middle of the back.
    let len = |p: &[(f64, f64)]| (p[7].0 - p[0].0).hypot(p[7].1 - p[0].1);
    // The width across the back: from one corner of the head to the other.
    let width = |p: &[(f64, f64)]| {
      let (a, b) = (p[1], p[p.len() - 1]);
      (a.0 - b.0).hypot(a.1 - b.1)
    };
    // sin 30° of the length, plus cos 30° of the base radius.
    let expected = 0.5 + 0.27 * 0.866;
    let ratio = len(&slanted) / len(&side_on);
    assert!((ratio - expected).abs() < 0.08, "{ratio}");
    assert!(
      (width(&slanted) / width(&side_on) - 1.0).abs() < 0.08,
      "{side_on:?} {slanted:?}"
    );
    // Pointing straight at the viewer, the head still shows its base.
    let head_on = head_points(&scene("{0.445, 1.067, -0.532}"));
    let r = len(&head_on) / len(&side_on);
    assert!(r > 0.2 && r < 0.4, "{r}");
  }

  // A head keeps its size on an arrow shorter than the head itself (up to
  // the perspective of its slightly different place in the scene).
  #[test]
  fn arrow3d_head_not_clamped_to_short_arrow() {
    let scene = |tip: &str| {
      svg(&format!(
        "Graphics3D[{{Arrow[{{{{0, 0, 0}}, {tip}}}], \
         Point[{{{{-1, -1, -1}}, {{1, 1, 1}}}}]}}]"
      ))
    };
    let short = head_area(&scene("{0.01, 0, 0}"));
    let long = head_area(&scene("{0.9, 0, 0}"));
    assert!((short - long).abs() < 0.2 * long, "{short} vs {long}");
  }

  /// The screen midpoint of every `<line>` piece stroked in `color`, with
  /// its position among the lines of `svg`.
  /// The line pieces drawn in `color`: each `<line>`, and each segment
  /// between consecutive points of a `<polyline>` (opaque pieces drawn one
  /// after another are joined into one), with the index of the SVG line
  /// that draws it and its midpoint.
  fn line_pieces(svg: &str, color: &str) -> Vec<(usize, (f64, f64))> {
    let attr = |l: &str, name: &str| -> f64 {
      let key = format!(" {name}=\"");
      let rest = &l[l.find(&key).unwrap() + key.len()..];
      rest[..rest.find('"').unwrap()].parse().unwrap()
    };
    let stroke = format!("stroke=\"{color}\"");
    let mut pieces = Vec::new();
    for (i, l) in svg.lines().enumerate() {
      if !l.contains(&stroke) {
        continue;
      }
      if l.starts_with("<line ") {
        let x = f64::midpoint(attr(l, "x1"), attr(l, "x2"));
        let y = f64::midpoint(attr(l, "y1"), attr(l, "y2"));
        pieces.push((i, (x, y)));
      } else if l.starts_with("<polyline ") {
        let pts = l["<polyline points=\"".len()..].split('"').next().unwrap();
        let pts: Vec<(f64, f64)> = pts
          .split(' ')
          .map(|xy| {
            let mut it = xy.split(',').map(|v| v.parse::<f64>().unwrap());
            (it.next().unwrap(), it.next().unwrap())
          })
          .collect();
        for w in pts.windows(2) {
          pieces.push((
            i,
            (f64::midpoint(w[0].0, w[1].0), f64::midpoint(w[0].1, w[1].1)),
          ));
        }
      }
    }
    pieces
  }

  // An explicit `PlotRange` cuts a 3D arrow off at the box like a `Line`:
  // the shaft stops at the box's faces and a head whose tip falls outside
  // the box is not drawn, while a head inside it keeps its place and size.
  #[test]
  fn plot_range_clips_3d_arrow() {
    let scene = |prims: &str| {
      svg(&format!(
        "Graphics3D[{{Red, Arrowheads[{{-0.1, 0.1}}], {prims}}}, \
         PlotRange -> {{{{-1, 1}}, {{-1, 1}}, {{-1, 1}}}}]"
      ))
    };
    let extent = |s: &str| {
      let xs: Vec<f64> = line_pieces(s, "rgb(255,0,0)")
        .into_iter()
        .map(|(_, (x, _))| x)
        .collect();
      assert!(!xs.is_empty(), "{s}");
      let lo = xs.iter().copied().fold(f64::INFINITY, f64::min);
      let hi = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
      (lo, hi)
    };

    // Both ends outside: no heads, and the shaft spans just the box.
    let through = scene("Arrow[{{-3, 0, 0}, {3, 0, 0}}]");
    assert!(head_tips(&through).is_empty(), "{through}");
    let line = scene("Line[{{-1, 0, 0}, {1, 0, 0}}]");
    let (a, b) = (extent(&through), extent(&line));
    assert!(
      (a.0 - b.0).abs() < 2.0 && (a.1 - b.1).abs() < 2.0,
      "{a:?} vs {b:?}"
    );

    // Tail outside, tip inside: only the head at the tip remains, exactly
    // where the arrow cut at the box puts it.
    let half = scene("Arrow[{{0, 0, -3}, {0, 0, 0.5}}]");
    let cut = scene("Arrow[{{0, 0, -1}, {0, 0, 0.5}}]");
    let tips = head_tips(&half);
    assert_eq!(tips.len(), 1, "{half}");
    let expected = head_tips(&cut)
      .into_iter()
      .min_by(|p, q| p.1.total_cmp(&q.1))
      .unwrap();
    assert!(
      (tips[0].0 - expected.0).abs() < 0.5
        && (tips[0].1 - expected.1).abs() < 0.5,
      "{tips:?} vs {expected:?}"
    );
    let tip_only = scene("Arrowheads[0.1], Arrow[{{0, 0, -1}, {0, 0, 0.5}}]");
    let (got, want) = (head_area(&half), head_area(&tip_only));
    assert!((got - want).abs() < 0.05 * want, "{got} vs {want}");
  }

  // An opaque solid hides the part of a 3D arrow inside or behind it: the
  // shaft is cut into depth-sorted pieces like a `Line`, so the sphere's
  // front faces are painted over the pieces they cover.
  #[test]
  fn opaque_sphere_hides_the_arrow_shaft_through_it() {
    let s = svg(
      "Graphics3D[{Red, Thickness[0.01], Arrow[{{-3, 0, 0}, {3, 0, 0}}], \
       White, Sphere[{0, 0, 0}, 1]}, Boxed -> False, ViewPoint -> {2, 2, 2}]",
    );
    let lines: Vec<&str> = s.lines().collect();
    let last_face = lines
      .iter()
      .rposition(|l| l.starts_with("<polygon") && l.contains("stroke"))
      .expect("sphere faces");
    // The sphere's outline on screen, from the extent of its faces.
    let (mut lo, mut hi) = ((f64::MAX, f64::MAX), (f64::MIN, f64::MIN));
    for l in lines
      .iter()
      .filter(|l| l.contains("stroke") && l.starts_with("<polygon"))
    {
      let pts = l["<polygon points=\"".len()..].split('"').next().unwrap();
      for xy in pts.split(' ') {
        let mut it = xy.split(',').map(|v| v.parse::<f64>().unwrap());
        let (x, y) = (it.next().unwrap(), it.next().unwrap());
        lo = (lo.0.min(x), lo.1.min(y));
        hi = (hi.0.max(x), hi.1.max(y));
      }
    }
    let center = (f64::midpoint(lo.0, hi.0), f64::midpoint(lo.1, hi.1));
    let radius = (hi.0 - lo.0) / 2.0;
    let pieces = line_pieces(&s, "rgb(255,0,0)");
    // The shaft is drawn on both sides of the sphere.
    assert!(
      pieces.iter().any(|&(_, (x, _))| x < center.0 - radius),
      "{s}"
    );
    assert!(
      pieces.iter().any(|&(_, (x, _))| x > center.0 + radius),
      "{s}"
    );
    // No piece over the middle of the sphere is painted on top of it.
    for &(i, (x, y)) in &pieces {
      let d = ((x - center.0).powi(2) + (y - center.1).powi(2)).sqrt();
      assert!(i < last_face || d > 0.8 * radius, "piece at {x},{y}: {s}");
    }
  }

  // A 3D arrowhead inside an opaque solid is hidden by it as well.
  #[test]
  fn opaque_sphere_hides_an_arrowhead_inside_it() {
    let s = svg(
      "Graphics3D[{Red, Arrowheads[0.05], Arrow[{{-3, 0, 0}, {0, 0, 0}}], \
       White, Sphere[{0, 0, 0}, 1]}, Boxed -> False]",
    );
    let lines: Vec<&str> = s.lines().collect();
    let head = lines
      .iter()
      .position(|l| {
        l.starts_with("<polygon") && l.contains("fill=\"rgb(255,0,0)\"")
      })
      .expect("arrowhead");
    let last_face = lines
      .iter()
      .rposition(|l| l.starts_with("<polygon") && l.contains("stroke"))
      .expect("sphere faces");
    assert!(head < last_face, "{s}");
  }

  // Two overlapping opaque spheres meet along a circle: the facets that
  // cross it are cut there, so the seam between a two-tone ball's halves
  // is a smooth line rather than the saw-toothed facet boundary.
  #[test]
  fn overlapping_opaque_spheres_meet_on_a_smooth_seam() {
    let s = svg(
      "Graphics3D[{Red, Sphere[{0, 0, 0}, 1], Blue, Sphere[{0, 0, 0.2}, 1]}, \
       Boxed -> False, ViewPoint -> {0, -3, 0}, \
       Lighting -> {{\"Ambient\", White}}]",
    );
    let ys = |color: &str| -> Vec<f64> {
      s.lines()
        .filter(|l| {
          l.starts_with("<polygon")
            && l.contains(&format!("fill=\"rgb({color})\""))
        })
        .flat_map(|l| {
          let pts = l.split("points=\"").nth(1).unwrap().split('"').next();
          pts
            .unwrap()
            .split(' ')
            .filter_map(|p| p.split(',').nth(1)?.parse::<f64>().ok())
            .collect::<Vec<_>>()
        })
        .collect()
    };
    let (red, blue) = (ys("255,0,0"), ys("0,0,255"));
    assert!(!red.is_empty() && !blue.is_empty(), "{s}");
    // The seam plane z = 0.1 passes through the eye, so it projects to one
    // horizontal line: the lower (red) ball lies below it on screen, the
    // upper (blue) one above.
    let red_top = red.iter().copied().fold(f64::INFINITY, f64::min);
    let blue_bottom = blue.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
      (red_top - blue_bottom).abs() < 1.5,
      "{red_top} {blue_bottom}"
    );
  }

  // A long straight segment is cut into pieces a few pixels long, so where
  // it passes into a surface it disappears close to the crossing rather
  // than up to an eighth of its length away.
  #[test]
  fn long_3d_line_is_cut_finely_for_depth_sorting() {
    let s =
      svg("Graphics3D[{Red, Line[{{-3, 0, 0}, {3, 0, 0}}]}, Boxed -> False]");
    assert!(line_pieces(&s, "rgb(255,0,0)").len() > 32, "{s}");
    // A short one is not cut at all.
    let s = svg(
      "Graphics3D[{Red, Line[{{0, 0, 0}, {0.01, 0, 0}}], \
       Point[{{-3, -3, -3}, {3, 3, 3}}]}, Boxed -> False]",
    );
    assert_eq!(line_pieces(&s, "rgb(255,0,0)").len(), 1, "{s}");
  }

  // The bounding box is drawn opaque, in the axis gray.
  #[test]
  fn box_edges_are_opaque() {
    let s = svg("Graphics3D[Cuboid[]]");
    assert!(s.contains("stroke=\"rgb(102,102,102)\" stroke-width=\"0.5\""));
    assert!(!s.contains("opacity=\"0.4\""));
  }
}

mod smooth_shading {
  use super::*;

  // A curved surface is lit at its corners and each facet is filled with
  // the gradient between them; flat faces keep one color.
  #[test]
  fn curved_surfaces_are_filled_with_gradients() {
    for code in [
      "Graphics3D[Sphere[]]",
      "Graphics3D[Cylinder[]]",
      "Graphics3D[Cone[]]",
      "Graphics3D[CapsuleShape[{{0, 0, 0}, {1, 1, 1}}, 0.3]]",
      "Plot3D[Sin[x y], {x, 0, 3}, {y, 0, 3}, Mesh -> None]",
    ] {
      let s = svg(code);
      assert!(s.contains("<linearGradient"), "{code}");
      assert!(s.contains("fill=\"url(#"), "{code}");
    }
    let flat = svg("Graphics3D[Cuboid[]]");
    assert!(!flat.contains("<linearGradient"), "{flat}");
  }

  // A parametric surface keeps its smooth shading when `Show` combines it
  // with other graphics (merging its `GraphicsComplex` of grid quads)
  // instead of drawing the plot's own picture.
  #[test]
  fn parametric_surface_in_show_is_smooth() {
    let torus = "ParametricPlot3D[{Cos[u] (3 + Cos[v]), Sin[v], \
                 Sin[u] (3 + Cos[v])}, {u, 0, 2 Pi}, {v, 0, 2 Pi}, \
                 Mesh -> False]";
    let s = svg(&format!(
      "Show[{torus}, Graphics3D[Sphere[{{0, 0, 0}}, 0.5]]]"
    ));
    let gradients = s.matches("fill=\"url(#").count();
    assert!(
      gradients * 2 > polygon_count(&s),
      "{gradients} of {}",
      polygon_count(&s)
    );
  }

  // Shared-vertex quads in a `GraphicsComplex` without outlines are shaded
  // as one smooth surface; the hard fold of a box keeps flat faces.
  #[test]
  fn graphics_complex_quads_are_smooth() {
    let n = 12;
    let pts = (0..=n)
      .flat_map(|i| {
        (0..=1).map(move |j| {
          let a = std::f64::consts::PI * i as f64 / n as f64;
          format!("{{{:.6}, {:.6}, {j}}}", a.cos(), a.sin())
        })
      })
      .collect::<Vec<_>>()
      .join(", ");
    let quads = (0..n)
      .map(|i| {
        let k = 2 * i + 1;
        format!("{{{}, {}, {}, {}}}", k, k + 2, k + 3, k + 1)
      })
      .collect::<Vec<_>>()
      .join(", ");
    let s = svg(&format!(
      "Graphics3D[GraphicsComplex[{{{pts}}}, {{EdgeForm[], \
       Polygon[{{{quads}}}]}}]]"
    ));
    assert!(s.contains("<linearGradient"), "{s}");
    let cube = svg(
      "Graphics3D[GraphicsComplex[{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, \
       {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}, \
       {EdgeForm[], Polygon[{{1, 2, 3, 4}, {5, 6, 7, 8}, {1, 2, 6, 5}, \
       {2, 3, 7, 6}, {3, 4, 8, 7}, {4, 1, 5, 8}}]}]]",
    );
    assert!(!cube.contains("<linearGradient"), "{cube}");
  }

  // The far side of a closed convex surface (a capsule) is hidden, so a
  // translucent one, whose far side shows, draws more facets.
  #[test]
  fn far_side_of_a_capsule_is_dropped() {
    let opaque = polygon_count(&svg(
      "Graphics3D[CapsuleShape[{{0, 0, 0}, {1, 1, 1}}, 0.3], Boxed -> False]",
    ));
    let glassy = polygon_count(&svg(
      "Graphics3D[{Opacity[0.5], CapsuleShape[{{0, 0, 0}, {1, 1, 1}}, \
       0.3]}, Boxed -> False]",
    ));
    assert!(glassy > opaque * 3 / 2, "{opaque} vs {glassy}");
  }

  // Of two opaque faces in one plane, the one given later is drawn on top.
  #[test]
  fn coplanar_faces_draw_in_order() {
    let s = svg(
      "Graphics3D[{Red, Polygon[{{0, 0, 0}, {2, 0, 0}, {2, 2, 0}, {0, 2, \
       0}}], Blue, Polygon[{{-1, -1, 0}, {5, -1, 0}, {-1, 5, 0}}]}]",
    );
    let colors: Vec<(u32, u32, u32)> = s
      .split("<polygon ")
      .skip(1)
      .filter_map(|p| {
        let rgb = p.split("fill=\"rgb(").nth(1)?.split(')').next()?;
        let v: Vec<u32> =
          rgb.split(',').filter_map(|c| c.parse().ok()).collect();
        Some((v[0], v[1], v[2]))
      })
      .collect();
    let last_red = colors.iter().rposition(|c| c.0 > c.2).unwrap();
    let first_blue = colors.iter().position(|c| c.2 > c.0).unwrap();
    assert!(last_red < first_blue, "{colors:?}");
  }

  /// The fill colors of the SVG's polygons (and of the paths faces cut
  /// into pieces are drawn as), in drawing order.
  fn fill_colors(s: &str) -> Vec<(u32, u32, u32)> {
    s.split('<')
      .filter(|tag| tag.starts_with("polygon ") || tag.starts_with("path "))
      .filter_map(|p| {
        let tag = p.split('>').next()?;
        let rgb = tag.split("fill=\"rgb(").nth(1)?.split(')').next()?;
        let v: Vec<u32> =
          rgb.split(',').filter_map(|c| c.parse().ok()).collect();
        Some((v[0], v[1], v[2]))
      })
      .collect()
  }

  // Two faces that lie in one plane up to a tilt of a few
  // hundred-thousandths of their size (one built from a rounded constant)
  // count as coplanar: the later one is drawn over all of the earlier one,
  // even where it lies a hair behind it, instead of the two being cut into a
  // patchwork or ordered by their centroids. Regression: a rhombic
  // triacontahedron rotated into place by `ArcTan[0.618]` showed patches of
  // the exact faces listed before it.
  #[test]
  fn nearly_coplanar_faces_draw_in_order() {
    for (tilt, shift) in [("0.00002", "0"), ("0.00002", "-0.00001")] {
      let s = svg(&format!(
        "Graphics3D[{{Red, Polygon[{{{{-1, -1, 0}}, {{1, -1, 0}}, {{1, 1, \
         0}}, {{-1, 1, 0}}}}], Blue, Translate[Polygon[{{{{-1, -1, \
         -{tilt}}}, {{1, -1, {tilt}}}, {{1, 1, {tilt}}}, {{-1, 1, \
         -{tilt}}}}}], {{0, 0, {shift}}}]}}, Lighting -> {{{{\"Ambient\", \
         White}}}}]"
      ));
      let colors = fill_colors(&s);
      let last_red = colors.iter().rposition(|c| c.0 > c.2).unwrap();
      let first_blue = colors.iter().position(|c| c.2 > c.0).unwrap();
      assert!(last_red < first_blue, "{shift}: {colors:?}");
    }
  }

  // A face a few ten-thousandths of the scene in front of a later face and
  // tilted against it by a fraction of a thousandth of a radian (a solid rotated by
  // `Pi/2 + 0.001`, scaled onto the faces of another one) still counts as
  // lying in its plane: Wolfram's depth buffer cannot tell them apart and
  // draws the later face over all of the earlier one.
  #[test]
  fn faces_a_hair_in_front_and_tilted_draw_in_order() {
    let s = svg(
      "Graphics3D[{Red, Rotate[Polygon[{{-1, -1, 0.0002}, {1, -1, 0.0002}, \
       {1, 1, 0.0002}, {-1, 1, 0.0002}}], 0.0005, {1, 0, 0}], Blue, \
       Polygon[{{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}}]}, \
       Lighting -> {{\"Ambient\", White}}]",
    );
    let colors = fill_colors(&s);
    let last_red = colors.iter().rposition(|c| c.0 > c.2).unwrap();
    let first_blue = colors.iter().position(|c| c.2 > c.0).unwrap();
    assert!(last_red < first_blue, "{colors:?}");
  }

  // A face behind a nearly coplanar pair, sharing an edge with the earlier
  // face of the pair, does not tangle the pair's order: the later face of
  // the pair still covers the earlier one everywhere.
  #[test]
  fn nearly_coplanar_pair_with_a_face_behind_draws_in_order() {
    let s = svg(
      "Graphics3D[{Red, Polygon[{{0, 0, 0}, {2, 0, 0}, {1, 1, -1}}], \
       Green, Polygon[{{0, 0, 0}, {2, 0, 0}, {2, 2, 0}, {0, 2, 0}}], \
       Blue, Polygon[{{0, 0, -0.00003}, {2, 0, 0.00001}, {2, 2, 0.00003}, \
       {0, 2, -0.00001}}]}, ViewPoint -> {0.3, -0.4, 3}, Lighting -> \
       {{\"Ambient\", White}}]",
    );
    let colors = fill_colors(&s);
    let last_green = colors.iter().rposition(|c| c.1 > c.2).unwrap();
    let first_blue = colors.iter().position(|c| c.2 > c.1).unwrap();
    assert!(last_green < first_blue, "{colors:?}");
  }

  // An opaque face lying exactly under a later opaque one is never seen, so
  // it is not drawn at all: left in, its color bleeds through the
  // anti-aliased seams between the triangles of the face on top. The copy
  // may list the same corners from another start or the other way round,
  // and may be moved onto the face by a `Translate`.
  #[test]
  fn opaque_face_under_an_identical_face_is_not_drawn() {
    let alone = svg(
      "Graphics3D[{Yellow, Polygon[{{0, 0, 0}, {2, 0, 0}, {3, 2, 0}, \
       {1, 2, 0}}]}, Boxed -> False]",
    );
    for under in [
      "Polygon[{{0, 0, 0}, {2, 0, 0}, {3, 2, 0}, {1, 2, 0}}]",
      "Polygon[{{3, 2, 0}, {1, 2, 0}, {0, 0, 0}, {2, 0, 0}}]",
      "Polygon[{{1, 2, 0}, {3, 2, 0}, {2, 0, 0}, {0, 0, 0}}]",
      "Translate[Polygon[{{0, 0, 5}, {2, 0, 5}, {3, 2, 5}, {1, 2, 5}}], \
       {0, 0, -5}]",
      "Translate[Polygon[{{0, 0, 0}, {2, 0, 0}, {3, 2, 0}, {1, 2, 0}}], \
       0*{1, 2, 3}]",
    ] {
      let stacked = svg(&format!(
        "Graphics3D[{{Cyan, {under}, Orange, {under}, Yellow, \
         Polygon[{{{{0, 0, 0}}, {{2, 0, 0}}, {{3, 2, 0}}, {{1, 2, 0}}}}]}}, \
         Boxed -> False]"
      ));
      assert_eq!(stacked, alone, "{under}");
    }
  }

  // Faces that only overlap, a translucent face on top, and a copy with an
  // outline the face on top does not repeat are all still drawn.
  #[test]
  fn faces_that_are_not_wholly_covered_are_kept() {
    let quad = "Polygon[{{0, 0, 0}, {2, 0, 0}, {3, 2, 0}, {1, 2, 0}}]";
    let one = polygon_count(&svg(&format!(
      "Graphics3D[{{Yellow, {quad}}}, Boxed -> False]"
    )));
    for scene in [
      // Shifted within the plane.
      format!("{{Cyan, Translate[{quad}, {{0.5, 0, 0}}], Yellow, {quad}}}"),
      // A different polygon on the same corners but one.
      format!(
        "{{Cyan, Polygon[{{{{0, 0, 0}}, {{2, 0, 0}}, {{3, 2, 0}}, \
         {{1, 3, 0}}}}], Yellow, {quad}}}"
      ),
      // The face on top lets the lower one show through.
      format!("{{Cyan, {quad}, Opacity[0.5], Yellow, {quad}}}"),
    ] {
      // A translucent face is filled as one `<path>` of its pieces.
      let drawn = svg(&format!("Graphics3D[{scene}, Boxed -> False]"));
      let n = polygon_count(&drawn) + drawn.matches("<path d=\"M").count();
      assert!(n > one, "{scene}: {n} vs {one}");
    }
    let outlined = svg(&format!(
      "Graphics3D[{{EdgeForm[{{Thick, Red}}], Cyan, {quad}, EdgeForm[], \
       Yellow, {quad}}}, Boxed -> False]"
    ));
    assert!(outlined.contains("stroke=\"rgb(255,0,0)\""), "{outlined}");
  }

  // A translucent face lying on an opaque one stays beneath it, even when
  // it is given later: only the opaque face's color shows through.
  #[test]
  fn translucent_face_on_opaque_face_stays_beneath() {
    for (first, second) in [
      ("Red, ", "Blue, Opacity[0.5], "),
      ("Blue, Opacity[0.5], ", "Opacity[1], Red, "),
    ] {
      let s = svg(&format!(
        "Graphics3D[{{{first}Polygon[{{{{0, 0, 0}}, {{2, 0, 0}}, \
         {{2, 2, 0}}, {{0, 2, 0}}}}], {second}Polygon[{{{{0, 0, 0}}, \
         {{2, 0, 0}}, {{2, 2, 0}}, {{0, 2, 0}}}}]}}, Boxed -> False]"
      ));
      let polys: Vec<&str> = s.split("<polygon ").skip(1).collect();
      assert!(!polys.is_empty(), "{s}");
      assert!(
        !polys.last().unwrap().contains("fill-opacity"),
        "the opaque face must be drawn last: {s}"
      );
    }
  }

  // Of two translucent faces in one plane, the one given later blends on
  // top when its corners run counterclockwise as seen by the viewer, and
  // beneath the earlier one otherwise. Regression: a translucent solid
  // holding a second translucent solid that shares some of its faces showed
  // those faces too much in the inner solid's color.
  #[test]
  fn coplanar_translucent_faces_are_layered_by_their_winding() {
    let red_over_blue = [(0, 0, 255), (255, 0, 0)];
    let blue_over_red = [(255, 0, 0), (0, 0, 255)];
    // Counterclockwise seen from above, then clockwise.
    let up = [
      "Polygon[{{0, 0, 0}, {2, 0, 0}, {0, 2, 0}}]",
      "Polygon[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}]",
    ];
    let down = [
      "Polygon[{{0, 2, 0}, {2, 0, 0}, {0, 0, 0}}]",
      "Polygon[{{0, 1, 0}, {1, 0, 0}, {0, 0, 0}}]",
    ];
    for (view, from_above) in [("{1, -2, 2}", true), ("{1, -2, -2}", false)] {
      for red in up.iter().chain(&down) {
        for (blues, blue_up) in [(up, true), (down, false)] {
          for blue in blues {
            for (red_opacity, blue_opacity) in [(0.3, 0.5), (0.8, 0.5)] {
              let s = svg(&format!(
                "Graphics3D[{{{{Opacity[{red_opacity}], Red, {red}}}, \
                 {{Opacity[{blue_opacity}], Blue, {blue}}}}}, \
                 Boxed -> False, ViewPoint -> {view}, \
                 Lighting -> {{{{\"Ambient\", White}}}}]"
              ));
              let expected = if blue_up == from_above {
                blue_over_red
              } else {
                red_over_blue
              };
              assert_eq!(fill_colors(&s), expected, "{view} {red} {blue}");
            }
          }
        }
      }
    }
  }

  /// A faceted solid given as a `GraphicsComplex` and squashed almost flat
  /// by an anisotropic `GeometricTransformation` (a relief embossed on a
  /// coin) keeps its facets lit apart: which facets blend is settled on the
  /// solid as given, not on its flattened image, whose folds have all but
  /// vanished. Regression: the flattened facets fell within the crease
  /// angle of one another, were averaged into one smooth blob, and the
  /// far side, too thin to be depth-sorted behind the near one, showed
  /// through along the edges in dark slivers.
  #[test]
  fn squashed_faceted_complex_keeps_its_facets() {
    let scene = |transform: &str| {
      svg(&format!(
        "Graphics3D[{{EdgeForm[None], GeometricTransformation[\
         GraphicsComplex[{{{{1, 0, 0}}, {{-1, 0, 0}}, {{0, 1, 0}}, \
         {{0, -1, 0}}, {{0, 0, 1}}, {{0, 0, -1}}}}, Polygon[{{{{1, 3, 5}}, \
         {{3, 2, 5}}, {{2, 4, 5}}, {{4, 1, 5}}, {{3, 1, 6}}, {{2, 3, 6}}, \
         {{4, 2, 6}}, {{1, 4, 6}}}}]], {transform}]}}, Boxed -> False, \
         ViewPoint -> {{0.4, 0.3, 3}}, PlotRange -> 1.2, \
         Lighting -> {{{{\"Ambient\", GrayLevel[0.3]}}, \
         {{\"Directional\", GrayLevel[0.5], {{0.3, 0.2, 1}}}}}}]"
      ))
    };
    for factor in ["0.05", "0.2", "0.999"] {
      for axis in ["{0, 0, 1}", "{0.1, 0.2, 1}"] {
        let s = scene(&format!("ScalingTransform[{factor}, {axis}]"));
        // Only the four facets turned to the viewer are drawn …
        assert_eq!(polygon_count(&s), 4, "{factor} {axis}: {s}");
        // … each flat in its own shade.
        assert!(!s.contains("<linearGradient"), "{factor} {axis}: {s}");
        let shades: std::collections::BTreeSet<String> = s
          .lines()
          .filter(|l| l.starts_with("<polygon"))
          .flat_map(fills)
          .collect();
        assert_eq!(shades.len(), 4, "{factor} {axis}: {shades:?}");
      }
    }
  }
}

mod edge_form_3d {
  use super::*;

  // The default outline is a black hairline on a face of any color, so it
  // is never lighter than its face (no gray rim around a black part
  // against a black `Background`).
  #[test]
  fn default_outline_is_never_lighter_than_its_face() {
    let triangle = "Polygon[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}]";
    let ambient = "Lighting -> {{\"Ambient\", White}}";
    for (color, fill, edge) in [
      ("Black", "rgb(0,0,0)", "rgb(0,0,0)"),
      ("RGBColor[0.1, 0.05, 0.2]", "rgb(26,13,51)", "rgb(0,0,0)"),
      ("RGBColor[0.1, 0.1, 0.6]", "rgb(26,26,153)", "rgb(0,0,0)"),
      ("White", "rgb(255,255,255)", "rgb(0,0,0)"),
    ] {
      let s = svg(&format!(
        "Graphics3D[{{{color}, {triangle}}}, Boxed -> False, {ambient}]"
      ));
      let face: Vec<&str> =
        s.lines().filter(|l| l.starts_with("<polygon")).collect();
      assert_eq!(face.len(), 1, "{s}");
      assert!(face[0].contains(&format!("fill=\"{fill}\"")), "{s}");
      assert!(
        face[0].contains(&format!("stroke=\"{edge}\" stroke-width=\"0.5\"")),
        "{s}"
      );
    }
  }

  // `EdgeForm[AbsoluteThickness[w]]` widens the outline and keeps it
  // black; `EdgeForm[color]` recolors it and keeps it a hairline.
  #[test]
  fn edge_form_keeps_the_default_it_does_not_name() {
    let thick =
      svg("Graphics3D[{EdgeForm[AbsoluteThickness[6]], White, Cuboid[]}]");
    assert!(
      thick.contains("stroke=\"rgb(0,0,0)\" stroke-width=\"6\""),
      "{thick}"
    );
    let red = svg("Graphics3D[{EdgeForm[Red], White, Cuboid[]}]");
    assert!(
      red.contains("stroke=\"rgb(255,0,0)\" stroke-width=\"0.5\""),
      "{red}"
    );
  }

  // A black part of a model on a black `Background` stays invisible, as
  // its outline is black too; an explicit `EdgeForm` color still wins,
  // and a transparent face keeps the default black wireframe.
  #[test]
  fn black_faces_keep_explicit_and_transparent_outlines() {
    let s =
      svg("Graphics3D[{Black, Cuboid[]}, Boxed -> False, Background -> Black]");
    assert!(
      s.lines()
        .filter(|l| l.starts_with("<line") || l.starts_with("<polygon"))
        .all(|l| !l.contains("stroke=") || l.contains("stroke=\"rgb(0,0,0)\"")),
      "{s}"
    );
    let red =
      svg("Graphics3D[{Black, EdgeForm[Red], Cuboid[]}, Boxed -> False]");
    assert!(red.contains("stroke=\"rgb(255,0,0)\""), "{red}");
    let clear =
      svg("Graphics3D[{Black, Opacity[0], Cuboid[]}, Boxed -> False]");
    assert!(clear.contains("stroke=\"rgb(0,0,0)\""), "{clear}");
  }

  // `EdgeForm[Dashed]` adds dashing to the edge style already in force.
  #[test]
  fn dashed_edges_keep_the_earlier_edge_color() {
    let s = svg(
      "Graphics3D[{EdgeForm[{Thick, Red}], Cuboid[{0, 0, 0}], EdgeForm[None], \
       Cuboid[{2, 0, 0}], EdgeForm[Dashed], Cuboid[{4, 0, 0}]}]",
    );
    let dashed: Vec<&str> = s
      .lines()
      .filter(|l| l.starts_with("<line ") && l.contains("stroke-dasharray"))
      .collect();
    assert!(dashed.len() >= 9, "{s}");
    assert!(dashed.iter().all(|l| l.contains("stroke=\"rgb(255,0,0)\"")));
  }

  // Dashed 3D lines get flat dash ends, as dashed 2D strokes do: round
  // caps would lengthen every dash by the line's thickness and close up
  // the gaps of a thick dashed curve. Solid opaque lines keep round caps.
  #[test]
  fn dashed_lines_have_butt_caps() {
    for (style, cap) in [
      ("Thick, Dashed", "butt"),
      ("Dashing[{0.02, 0.03}]", "butt"),
      ("Thick", "round"),
    ] {
      for prim in [
        "Line[{{0, 0, 0}, {2, 1, 1}}]",
        "Line[Table[{Cos[t], Sin[t], 0}, {t, 0, 2 Pi, Pi/12}]]",
      ] {
        let s = svg(&format!(
          "Graphics3D[{{Red, {style}, {prim}}}, Boxed -> False]"
        ));
        let strokes: Vec<&str> = s
          .lines()
          .filter(|l| {
            (l.starts_with("<line ") || l.starts_with("<polyline "))
              && l.contains("stroke=\"rgb(255,0,0)\"")
          })
          .collect();
        assert!(!strokes.is_empty(), "{s}");
        let want = format!("stroke-linecap=\"{cap}\"");
        assert!(strokes.iter().all(|l| l.contains(&want)), "{style}: {s}");
      }
    }
    // A dashed ParametricPlot3D curve as well.
    let s = svg(
      "ParametricPlot3D[{Cos[r], Sin[r], 0}, {r, 0, 2 Pi}, \
       PlotStyle -> {Thick, Red, Dashed}]",
    );
    let dashed: Vec<&str> = s
      .lines()
      .filter(|l| l.contains("stroke-dasharray"))
      .collect();
    assert!(!dashed.is_empty(), "{s}");
    assert!(
      dashed
        .iter()
        .all(|l| !l.contains("stroke-linecap=\"round\""))
    );
  }

  // `FaceForm[None]` leaves the faces unfilled: only the outlines that
  // `EdgeForm` asks for are drawn.
  #[test]
  fn face_form_none_draws_only_the_edges() {
    let s = svg(
      "Graphics3D[{EdgeForm[Red], FaceForm[None], Cuboid[]}, \
       Boxed -> False]",
    );
    assert_eq!(polygon_count(&s), 0, "{s}");
    assert!(s.contains("<line ") && s.contains("stroke=\"rgb(255,0,0)\""));
    // Lines after it keep their own color and opacity.
    let s = svg(
      "Graphics3D[{FaceForm[None], Cuboid[], Blue, \
       Line[{{0, 0, 0}, {2, 2, 2}}]}, Boxed -> False]",
    );
    assert_eq!(polygon_count(&s), 0, "{s}");
    assert!(s.contains("stroke=\"rgb(0,0,255)\""), "{s}");
  }

  // The bare `FaceForm[]` draws no faces either, as `FaceForm[None]`
  // does, also inside a `GeometricTransformation`.
  #[test]
  fn bare_face_form_draws_only_the_edges() {
    let s =
      svg("Graphics3D[{EdgeForm[Red], FaceForm[], Cuboid[]}, Boxed -> False]");
    assert_eq!(polygon_count(&s), 0, "{s}");
    assert!(s.contains("<line ") && s.contains("stroke=\"rgb(255,0,0)\""));
    let polygon = |face: &str| {
      svg(&format!(
        "Graphics3D[GeometricTransformation[{{{face}Polygon[{{{{0, 0, 0}}, \
         {{1, 0, 0}}, {{0, 1, 0}}}}]}}, {{{{{{2, 0, 0}}, {{0, 2, 0}}, \
         {{0, 0, 2}}}}, {{0, 0, 1}}}}], Boxed -> False]"
      ))
    };
    let bare = polygon("FaceForm[], ");
    assert_eq!(bare, polygon("FaceForm[None], "));
    assert!(bare.contains("fill-opacity=\"0\""), "{bare}");
    assert!(!polygon("").contains("fill-opacity=\"0\""));
  }

  // A later `FaceForm[color]` fills the faces again.
  #[test]
  fn face_form_color_after_none_fills_faces_again() {
    let s = svg(
      "Graphics3D[{FaceForm[None], Cuboid[], FaceForm[Red], \
       Cuboid[{2, 0, 0}]}, Boxed -> False, Lighting -> {{\"Ambient\", White}}]",
    );
    assert!(polygon_count(&s) > 0, "{s}");
    assert!(fills(&s).contains("255,0,0"), "{s}");
  }
}

mod contour_plot3d_mesh {
  use super::*;

  // The default mesh follows the planes of the sampling grid.
  #[test]
  fn default_mesh_is_drawn() {
    let mesh = |opt: &str| {
      svg(&format!(
        "ContourPlot3D[x^2 + y^2 - z^2 == 1, {{x, -2, 2}}, {{y, -2, 2}}, \
         {{z, -2, 2}}, PlotPoints -> 8{opt}]"
      ))
      .matches("stroke=\"#000000a0\"")
      .count()
    };
    assert!(mesh("") > 50);
    assert_eq!(mesh(", Mesh -> None"), 0);
  }
}

mod face_grids {
  use super::*;

  #[test]
  fn face_grids_draw_light_lines() {
    let grid = "stroke=\"rgb(217,217,217)\"";
    assert!(svg("Graphics3D[Sphere[], FaceGrids -> All]").contains(grid));
    assert!(!svg("Graphics3D[Sphere[]]").contains(grid));
    // Only the asked face's lines, and none along a `None` direction.
    let one =
      svg("Graphics3D[Sphere[], FaceGrids -> {{{0, 1, 0}, {None, {0}}}}]");
    assert_eq!(one.matches(grid).count(), 20, "{one}");
  }

  // `{x, ""}` is a tick mark without a number.
  #[test]
  fn empty_tick_labels_are_not_numbered() {
    let s = svg(
      "Graphics3D[Cuboid[], Axes -> True, Ticks -> {{{0.5, \"\"}}, None, \
       None}]",
    );
    assert!(!s.contains(">0.5<"), "{s}");
  }
}

mod charts_3d {
  use super::*;

  #[test]
  fn bubble_chart_3d_draws_spheres() {
    clear_state();
    assert_eq!(
      interpret(
        "g = BubbleChart3D[{{1, 2, 3, 1}, {2, 1, 2, 8}}]; \
         {Head[g], Length[Cases[g, _Sphere, Infinity]]}"
      )
      .unwrap(),
      "{Graphics3D, 2}"
    );
    assert!(
      polygon_count(&svg("BubbleChart3D[{{1, 2, 3, 1}, {2, 1, 2, 8}}]")) > 100
    );
  }

  // The pie's rounded wall is shaded smoothly.
  #[test]
  fn pie_chart_3d_wall_is_smooth() {
    assert!(svg("PieChart3D[{3, 5, 2, 4}]").contains("<linearGradient"));
  }

  /// The `(x, y)` of the `<text>` whose content is `label`.
  fn label_at(svg: &str, label: &str) -> (f64, f64) {
    let end = svg
      .find(&format!(">{label}</text>"))
      .unwrap_or_else(|| panic!("no label {label} in {svg}"));
    let start = svg[..end].rfind("<text").unwrap();
    let tag = &svg[start..end];
    let attr = |name: &str| -> f64 {
      let i = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
      tag[i..].split('"').next().unwrap().parse().unwrap()
    };
    (attr("x"), attr("y"))
  }

  // `Style[label, color, size]` chart labels keep their color and size.
  #[test]
  fn pie_chart_3d_styled_labels() {
    let s = svg(
      "PieChart3D[{1, 2}, ChartLabels -> \
       {Style[\"a\", White, 14], Style[\"b\", Red]}]",
    );
    assert!(s.contains("font-size=\"14\" fill=\"rgb(255,255,255)\">a<"));
    assert!(s.contains("font-size=\"12\" fill=\"rgb(255,0,0)\">b<"));
  }

  // `SectorOrigin -> {θ, r0}` leaves a hole of radius `r0` (in ring
  // widths), so a slice's label moves out from the center to the middle
  // of the remaining ring, and its inner wall adds faces.
  #[test]
  fn pie_chart_3d_sector_origin_hole() {
    let plain = svg("PieChart3D[{1, 1}, ChartLabels -> {\"a\", \"b\"}]");
    let ring = svg(
      "PieChart3D[{1, 1}, ChartLabels -> {\"a\", \"b\"}, \
       SectorOrigin -> {Automatic, 1}]",
    );
    // "a" spans the back half, "b" the front half of the pie.
    let (_, plain_a) = label_at(&plain, "a");
    let (_, plain_b) = label_at(&plain, "b");
    let (_, ring_a) = label_at(&ring, "a");
    let (_, ring_b) = label_at(&ring, "b");
    assert!(ring_a < plain_a, "{ring_a} {plain_a}");
    assert!(ring_b > plain_b, "{ring_b} {plain_b}");
    assert!(
      ring.matches("<polygon").count() > plain.matches("<polygon").count()
    );
  }

  // The default runs clockwise from nine o'clock; a sector origin of
  // `{0, "Counterclockwise"}` starts at three o'clock instead.
  #[test]
  fn pie_chart_3d_sector_origin_angle() {
    let labels = "ChartLabels -> {\"a\", \"b\"}";
    let default = svg(&format!("PieChart3D[{{1, 3}}, {labels}]"));
    let (a_x, a_y) = label_at(&default, "a");
    let (b_x, b_y) = label_at(&default, "b");
    // The small slice "a" is in the upper left quadrant.
    assert!(a_x < b_x && a_y < b_y);
    let ccw = svg(&format!(
      "PieChart3D[{{1, 3}}, {labels}, \
       SectorOrigin -> {{0, \"Counterclockwise\"}}]"
    ));
    let (a_x, a_y) = label_at(&ccw, "a");
    let (b_x, b_y) = label_at(&ccw, "b");
    // …and now in the upper right one.
    assert!(a_x > b_x && a_y < b_y);
  }
}

mod scattered_list_plot3d {
  use super::*;

  // Scattered points are drawn on their own triangulation, so the surface
  // reaches each point's height (a resampled grid shaved the peak off).
  #[test]
  fn surface_reaches_the_data_peak() {
    let s = svg(
      "ListPlot3D[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}, \
       {0.37, 0.61, 2}}]",
    );
    assert!(s.contains(">2.0<") || s.contains(">2<"), "{s}");
  }
}

#[test]
fn raster_volume_colors_do_not_expose_triangle_lighting() {
  let s = svg("Graphics3D[Raster3D[{{{{1,0,0}}}}],Boxed->False]");
  assert!(s.contains("fill=\"rgb(255,0,0)\""));
  assert!(s.split("<polygon").skip(1).all(|p| {
    p.split('>')
      .next()
      .unwrap()
      .contains("fill=\"rgb(255,0,0)\"")
  }));
}

// A dense opaque volume is drawn at full resolution: averaging blocks of
// ±1 voxels (clamped to black and white) would turn them gray.
#[test]
fn dense_raster_volume_keeps_every_voxel_color() {
  let s = svg(
    "Graphics3D[Raster3D[Table[(-1)^(i + j + k), {i, 16}, {j, 16}, {k, 16}]]]",
  );
  let fills: std::collections::BTreeSet<&str> = s
    .split("<polygon")
    .skip(1)
    .filter_map(|p| p.split("fill=\"").nth(1)?.split('"').next())
    .collect();
  assert_eq!(
    fills.into_iter().collect::<Vec<_>>(),
    ["rgb(0,0,0)", "rgb(255,255,255)"]
  );
}

// Equal neighbors on a face of a solid volume merge, so a uniform volume is
// just its six box faces however many voxels it has.
#[test]
fn uniform_raster_volume_is_six_faces() {
  let s = svg("Graphics3D[Raster3D[ConstantArray[0.5, {20, 20, 20}]]]");
  assert_eq!(s.matches("<polygon").count(), 12);
  assert!(s.contains("fill=\"rgb(128,128,128)\""));
}

mod per_axis_options {
  use super::*;

  // `PlotRange -> {{x0, x1}, All, All}` pins only the first axis; the
  // others keep the extent of the contents, padded like any automatic
  // range (wolframscript's `AbsoluteOptions` reports a padding of
  // `{{0, 0}, {1/24, 1/24}, {1/16, 1/16}}`).
  #[test]
  fn plot_range_mixing_intervals_and_all() {
    for spec in ["{{0, 4}, All, All}", "{{0, 4}, Automatic, Full}"] {
      assert_eq!(
        svg(&format!(
          "Graphics3D[Line[{{{{1, 0, 0}}, {{2, 2, 3}}}}], Axes -> True, \
           PlotRange -> {spec}]"
        )),
        svg(
          "Graphics3D[Line[{{1, 0, 0}, {2, 2, 3}}], Axes -> True, \
           PlotRange -> {{0, 4}, {0, 2}, {0, 3}}, \
           PlotRangePadding -> {0, Scaled[0.02], Scaled[0.02]}]"
        ),
        "{spec}"
      );
    }
  }

  #[test]
  fn plot_range_mixing_intervals_and_all_widens_the_box() {
    // The pinned x interval reaches past the data, so its far tick shows.
    let s = svg(
      "Graphics3D[Line[{{1, 0, 0}, {2, 1, 1}}], Axes -> True, \
       PlotRange -> {{0, 4}, All, All}]",
    );
    assert!(s.contains(">4<"), "{s}");
  }

  // `Axes -> {False, True, True}` draws the y and z axes only.
  #[test]
  fn axes_list_turns_off_single_axes() {
    let all = svg(
      "Graphics3D[Line[{{0, 0, 0}, {4, 1, 1}}], Axes -> True, \
       AxesLabel -> {\"xx\", \"yy\", \"zz\"}]",
    );
    assert!(all.contains(">4<") && all.contains(">xx<"), "{all}");
    let some = svg(
      "Graphics3D[Line[{{0, 0, 0}, {4, 1, 1}}], Axes -> {False, True, True}, \
       AxesLabel -> {\"xx\", \"yy\", \"zz\"}]",
    );
    assert!(!some.contains(">4<") && !some.contains(">xx<"), "{some}");
    assert!(some.contains(">yy<") && some.contains(">zz<"), "{some}");
  }

  #[test]
  fn axes_list_of_all_false_draws_no_axes() {
    assert_eq!(
      svg(
        "Graphics3D[Line[{{0, 0, 0}, {4, 1, 1}}], Axes -> {False, False, False}]"
      ),
      svg("Graphics3D[Line[{{0, 0, 0}, {4, 1, 1}}], Axes -> False]")
    );
  }
}

mod box_and_tick_styles {
  use super::*;

  // A lone number asks for equal sides, like `{1, 1, 1}`.
  #[test]
  fn scalar_box_ratios_is_a_cube() {
    assert_eq!(
      svg("Graphics3D[Line[{{0, 0, 0}, {4, 1, 2}}], BoxRatios -> 1]"),
      svg("Graphics3D[Line[{{0, 0, 0}, {4, 1, 2}}], BoxRatios -> {1, 1, 1}]")
    );
    assert_ne!(
      svg("Graphics3D[Line[{{0, 0, 0}, {4, 1, 2}}], BoxRatios -> 1]"),
      svg("Graphics3D[Line[{{0, 0, 0}, {4, 1, 2}}]]")
    );
  }

  // `TicksStyle -> {sx, sy, sz}` colors each axis's ticks and labels.
  #[test]
  fn ticks_style_colors_each_axis() {
    let s = svg(
      "Graphics3D[Line[{{0, 0, 0}, {4, 1, 1}}], Axes -> True, \
       TicksStyle -> {Red, Directive[14, Blue], None}]",
    );
    assert!(s.contains("stroke=\"rgb(255,0,0)\""), "{s}");
    assert!(s.contains("fill=\"rgb(255,0,0)\""), "{s}");
    assert!(s.contains("fill=\"rgb(0,0,255)\""), "{s}");
  }

  #[test]
  fn single_ticks_style_colors_all_axes() {
    let s = svg(
      "Graphics3D[Line[{{0, 0, 0}, {4, 1, 1}}], Axes -> True, \
       TicksStyle -> Orange]",
    );
    let orange = "fill=\"rgb(255,128,0)\"";
    assert!(s.matches(orange).count() >= 6, "{s}");
  }

  // A font size in `TicksStyle` sizes the tick labels of the axes it
  // styles, overriding a `LabelStyle` size.
  #[test]
  fn ticks_style_font_size_sizes_tick_labels() {
    let s = svg(
      "Graphics3D[Line[{{0, 0, 0}, {4, 1, 1}}], Axes -> True, \
       TicksStyle -> Directive[17, Gray]]",
    );
    let gray17 = "font-size=\"17\" fill=\"rgb(128,128,128)\"";
    assert!(s.matches(gray17).count() >= 6, "{s}");
    assert!(!s.contains("font-size=\"10\""), "{s}");

    let s = svg(
      "Graphics3D[Line[{{0, 0, 0}, {4, 1, 1}}], Axes -> True, \
       LabelStyle -> 12, TicksStyle -> {Red, 19, Blue}]",
    );
    assert!(s.contains("font-size=\"12\" fill=\"rgb(255,0,0)\""), "{s}");
    assert!(s.contains("font-size=\"19\""), "{s}");
    assert!(s.contains("font-size=\"12\" fill=\"rgb(0,0,255)\""), "{s}");
  }

  // `Plot3D` styles its tick labels with `TicksStyle` too.
  #[test]
  fn plot3d_ticks_style_colors_and_sizes_tick_labels() {
    let s = svg(
      "Plot3D[x y, {x, 0, 1}, {y, 0, 1}, PlotPoints -> 5, Mesh -> None, \
       TicksStyle -> Directive[15, Red]]",
    );
    let red15 = "font-size=\"15\" fill=\"rgb(255,0,0)\"";
    assert!(s.matches(red15).count() >= 6, "{s}");
  }

  // Options of a parametric plot carry into `Show`, where a mixed
  // `PlotRange` then widens one axis.
  #[test]
  fn parametric_plot_options_survive_show() {
    let s = svg(
      "Show[ParametricPlot3D[{t, Sin[t], Cos[t]}, {t, 0, 4}, \
       TicksStyle -> {Red, Blue, Green}, BoxRatios -> 1], \
       PlotRange -> {{0, 8}, All, All}]",
    );
    assert!(
      s.contains("fill=\"rgb(255,0,0)\"") && s.contains(">8<"),
      "{s}"
    );
  }
}

mod box_and_label_options {
  use super::*;

  /// The `(x, y)` position of the `<text>` element drawing `label`.
  fn label_position(svg: &str, label: &str) -> (f64, f64) {
    let end = svg
      .find(&format!(">{label}</text>"))
      .unwrap_or_else(|| panic!("no {label} label:\n{svg}"));
    let tag = &svg[svg[..end].rfind("<text").unwrap()..end];
    let attr = |name: &str| -> f64 {
      let rest =
        &tag[tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3..];
      rest[..rest.find('"').unwrap()].parse().unwrap()
    };
    (attr("x"), attr("y"))
  }

  /// Regression: a single, non-list `AxesLabel -> lbl` names the z axis of
  /// a 3D picture (as it names the y axis in 2D), not the x axis. With only
  /// the z axis shown, the label was dropped.
  #[test]
  fn single_axes_label_names_the_z_axis() {
    let only_z = svg(
      "Graphics3D[Cuboid[{0, 0, 0}, {1, 1, 10}], Boxed -> False, \
       ViewPoint -> Front, Axes -> {False, False, True}, \
       AxesLabel -> \"meters\"]",
    );
    assert!(only_z.contains(">meters</text>"), "{only_z}");

    // With all three axes drawn, the label sits beside the vertical axis,
    // halfway up, rather than below the box like the x axis label.
    let s = svg(
      "Graphics3D[Cuboid[], ViewPoint -> Front, Axes -> True, \
       AxesLabel -> \"zed\", ImageSize -> 300]",
    );
    let (_, height) = size(&s);
    let (_, y) = label_position(&s, "zed");
    assert!(
      (y - height / 2.0).abs() < height / 4.0,
      "{y} of {height}\n{s}"
    );
    let as_list = svg(
      "Graphics3D[Cuboid[], ViewPoint -> Front, Axes -> True, \
       AxesLabel -> {None, None, \"zed\"}, ImageSize -> 300]",
    );
    assert_eq!(label_position(&as_list, "zed"), label_position(&s, "zed"));

    // The same goes for a surface plot.
    let surface = svg(&format!("{SURFACE}, AxesLabel -> \"height\"]"));
    let listed = svg(&format!(
      "{SURFACE}, AxesLabel -> {{None, None, \"height\"}}]"
    ));
    assert_eq!(
      label_position(&surface, "height"),
      label_position(&listed, "height")
    );
  }

  const SURFACE: &str = "Plot3D[x y, {x, 0, 1}, {y, 0, 1}, PlotPoints -> 5, \
     Mesh -> None";

  #[test]
  fn plot3d_draws_its_epilog() {
    let s = svg(&format!(
      "{SURFACE}, Epilog -> Inset[Text[\"surface title\"], {{Center, Top}}, \
       {{Center, Top}}]]"
    ));
    assert!(s.contains("surface title"));
  }

  #[test]
  fn plot3d_draws_its_prolog() {
    let s = svg(&format!(
      "{SURFACE}, Prolog -> Text[\"backdrop\", Scaled[{{0.5, 0.5}}]]]"
    ));
    assert!(s.contains("backdrop"));
  }

  #[test]
  fn dashed_box_style_dashes_the_box_edges() {
    for expr in [
      format!("{SURFACE}, BoxStyle -> {{Black, Dashed}}]"),
      "Graphics3D[Cuboid[], BoxStyle -> Directive[Red, Dashed]]".to_string(),
    ] {
      assert!(
        svg(&expr).contains("stroke-dasharray"),
        "no dashed box edges for {expr}"
      );
    }
    assert!(!svg(&format!("{SURFACE}]")).contains("stroke-dasharray"));
  }

  #[test]
  fn box_style_color_and_thickness_apply_to_the_box_edges() {
    let s = svg(&format!(
      "{SURFACE}, BoxStyle -> {{Red, AbsoluteThickness[2]}}]"
    ));
    assert!(s.contains("stroke=\"rgb(255,0,0)\" stroke-width=\"2"));
    let s = svg("Graphics3D[Cuboid[], BoxStyle -> Blue]");
    assert!(s.contains("stroke=\"rgb(0,0,255)\""));
  }

  /// The box `<line>`s an SVG draws in `stroke`: whether there are any,
  /// and whether every one of them carries `opacity`.
  fn lines_with_opacity(s: &str, stroke: &str, opacity: &str) -> bool {
    let lines: Vec<&str> = s
      .split("<line ")
      .skip(1)
      .filter_map(|l| l.split('>').next())
      .filter(|l| l.contains(&format!("stroke=\"{stroke}\"")))
      .collect();
    !lines.is_empty()
      && lines
        .iter()
        .all(|l| l.contains(&format!("opacity=\"{opacity}\"")))
  }

  #[test]
  fn translucent_box_style_fades_the_box_edges() {
    for expr in [
      format!("{SURFACE}, BoxStyle -> RGBColor[0, 0, 1, 0.3]]"),
      format!("{SURFACE}, BoxStyle -> Directive[Blue, Opacity[0.3]]]"),
      "Graphics3D[Cuboid[], BoxStyle -> RGBColor[0, 0, 1, 0.3]]".to_string(),
      "Graphics3D[Cuboid[], BoxStyle -> {Blue, Opacity[0.3]}]".to_string(),
    ] {
      assert!(
        lines_with_opacity(&svg(&expr), "rgb(0,0,255)", "0.3"),
        "box edges not translucent for {expr}"
      );
    }
  }

  #[test]
  fn translucent_axes_style_fades_the_axis_lines_and_ticks() {
    for expr in [
      format!("{SURFACE}, AxesStyle -> RGBColor[1, 0, 0, 0.2]]"),
      "Graphics3D[Cuboid[], Axes -> True, AxesStyle -> RGBColor[1, 0, 0, 0.2]]"
        .to_string(),
      "Graphics3D[Cuboid[], Axes -> True, AxesStyle -> Directive[Red, \
       Opacity[0.2]]]"
        .to_string(),
    ] {
      // The alpha is applied once, not squared.
      assert!(
        lines_with_opacity(&svg(&expr), "rgb(255,0,0)", "0.2"),
        "axes not translucent for {expr}"
      );
    }
    // An opaque axis color adds no opacity.
    let s = svg("Graphics3D[Cuboid[], Axes -> True, AxesStyle -> Red]");
    assert!(s.contains("stroke=\"rgb(255,0,0)\""));
    assert!(!s.contains("opacity=\""));
  }

  #[test]
  fn label_style_font_size_sizes_the_tick_labels() {
    for expr in [
      format!("{SURFACE}, LabelStyle -> 16]"),
      format!("{SURFACE}, LabelStyle -> {{FontSize -> 16, Bold}}]"),
      "Graphics3D[Cuboid[], Axes -> True, LabelStyle -> 16]".to_string(),
    ] {
      let s = svg(&expr);
      assert!(s.contains("font-size=\"16\""), "no 16pt labels for {expr}");
      assert!(!s.contains("font-size=\"10\""), "10pt ticks left in {expr}");
    }
  }
}

mod internal_cut_seams {
  use super::*;

  /// The point count of every filled `<polygon>` an SVG draws.
  fn polygon_point_counts(svg: &str) -> Vec<usize> {
    svg
      .split("<polygon points=\"")
      .skip(1)
      .filter_map(|s| s.split('"').next())
      .map(|pts| pts.split_whitespace().count())
      .collect()
  }

  const SQUARE: &str = "Polygon[{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}]";

  /// Each half of a fan-triangulated face reaches across the diagonal it
  /// was split along with a thin band, so the halves overlap and no
  /// anti-aliasing seam traces the cut.
  #[test]
  fn fan_halves_overlap_across_the_cut() {
    let s = svg(&format!("Graphics3D[{SQUARE}, Boxed -> False]"));
    assert_eq!(polygon_point_counts(&s), vec![5, 5], "{s}");
  }

  /// Every triangle of a hexagon fan widens across each of its cuts: the
  /// end triangles have one, the middle ones two.
  #[test]
  fn every_cut_of_a_larger_fan_widens() {
    let s = svg(
      "Graphics3D[Polygon[Table[{Cos[t], Sin[t], 0}, {t, 0, 5 Pi/3, Pi/3}]], Boxed -> False]",
    );
    let mut counts = polygon_point_counts(&s);
    counts.sort_unstable();
    assert_eq!(counts, vec![5, 5, 7, 7], "{s}");
  }

  /// Cube faces are fan-triangulated quads as well.
  #[test]
  fn cuboid_faces_widen() {
    let s = svg("Graphics3D[Cuboid[], Boxed -> False]");
    let counts = polygon_point_counts(&s);
    assert_ne!(counts, [] as [usize; 0]);
    assert!(counts.iter().all(|&n| n == 5), "{counts:?}");
  }

  /// A lone triangle has no internal cut to widen.
  #[test]
  fn lone_triangle_keeps_three_corners() {
    let s = svg(
      "Graphics3D[Polygon[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}], Boxed -> False]",
    );
    assert_eq!(polygon_point_counts(&s), vec![3], "{s}");
  }

  /// Overlapping translucent halves would darken the diagonal, so they
  /// do not widen.
  #[test]
  fn translucent_faces_keep_three_corners() {
    let s = svg(&format!(
      "Graphics3D[{{Opacity[0.5], {SQUARE}}}, Boxed -> False]"
    ));
    // A translucent face's pieces are filled as one `<path>` instead.
    let counts = polygon_point_counts(&s);
    assert!(counts.iter().all(|&n| n == 3), "{s}");
  }

  /// The polygons' corners, parsed from their `points` attributes.
  fn polygon_points(svg: &str) -> Vec<Vec<(f64, f64)>> {
    svg
      .split("<polygon points=\"")
      .skip(1)
      .filter_map(|s| s.split('"').next())
      .map(|pts| {
        pts
          .split_whitespace()
          .map(|p| {
            let (x, y) = p.split_once(',').unwrap();
            (x.parse().unwrap(), y.parse().unwrap())
          })
          .collect()
      })
      .collect()
  }

  /// Without a drawn outline, each opaque half of a flat face still
  /// reaches across the diagonal, but only into the other half (the band
  /// slides along its edges), so the face keeps its exact outline.
  #[test]
  fn edgeless_flat_halves_overlap_within_the_face() {
    let s = svg(&format!(
      "Graphics3D[{{EdgeForm[], {SQUARE}}}, Boxed -> False]"
    ));
    let halves = polygon_points(&s);
    assert_eq!(halves.iter().map(Vec::len).collect::<Vec<_>>(), [5, 5]);
    // The diagonal's ends are the corners both halves share; each half's
    // own corner is the point farthest from that diagonal.
    let diagonal: Vec<(f64, f64)> = halves[0]
      .iter()
      .filter(|p| halves[1].contains(p))
      .copied()
      .collect();
    assert_eq!(diagonal.len(), 2, "{s}");
    let (d0, d1) = (diagonal[0], diagonal[1]);
    let off = |p: &(f64, f64)| {
      ((d1.0 - d0.0) * (p.1 - d0.1) - (d1.1 - d0.1) * (p.0 - d0.0)).abs()
    };
    let corner = |half: &Vec<(f64, f64)>| {
      *half
        .iter()
        .max_by(|a, b| off(a).total_cmp(&off(b)))
        .unwrap()
    };
    let quad = [d0, corner(&halves[0]), d1, corner(&halves[1])];
    // Every point lies inside the quad, up to the 0.1 rounding.
    let area = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| {
      (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
    };
    let orientation = area(quad[0], quad[1], quad[2]).signum();
    for p in halves.iter().flatten() {
      for i in 0..4 {
        let (a, b) = (quad[i], quad[(i + 1) % 4]);
        let len = (b.0 - a.0).hypot(b.1 - a.1);
        assert!(
          orientation * area(a, b, *p) / len > -0.15,
          "{p:?} leaves the face: {s}"
        );
      }
    }
  }

  /// The halves of a side of an edgeless `Cuboid` overlap each other, but
  /// never the neighboring sides, which are lit in other colors: each
  /// triangle gains exactly the two corners of the band across its one
  /// diagonal.
  #[test]
  fn edgeless_cuboid_sides_overlap_only_their_own_halves() {
    for scene in [
      "{EdgeForm[], Cuboid[]}",
      "{EdgeForm[], Red, Cuboid[{0, 0, 0}, {2, 1, 3}]}",
    ] {
      let s = svg(&format!("Graphics3D[{scene}, Boxed -> False]"));
      assert_eq!(polygon_point_counts(&s), vec![5; 12], "{s}");
      assert!(!s.contains("<line "), "{s}");
    }
  }
}

/// A "perforated" face is one polygon running round its outline, across a
/// bridge to an inner copy shrunk toward the center, and round that copy
/// (`Join[pts, {p1}, inner, {q1}]`). Wolfram fills it with the even-odd
/// rule, which also settles the two extremes of the shrink factor.
mod perforated_faces {
  use super::*;

  /// The corners as a Wolfram list `{{x, y, z}, …}`.
  fn coords(outline: &[[i64; 3]]) -> String {
    let pts: Vec<String> = outline
      .iter()
      .map(|p| format!("{{{}, {}, {}}}", p[0], p[1], p[2]))
      .collect();
    format!("{{{}}}", pts.join(", "))
  }

  /// The face's corners, then the inner ring `{1 - d, d} . {p, center}`.
  fn perforated(outline: &[[i64; 3]], d: &str) -> String {
    let pts = coords(outline);
    format!(
      "With[{{pts = {pts}, d = {d}}}, Module[{{inner = Map[{{1 - d, d}} . {{#, Mean[pts]}} &, pts]}}, \
       Polygon[Join[pts, pts[[{{1}}]], inner, inner[[{{1}}]]]]]]"
    )
  }

  const SQUARE: [[i64; 3]; 4] = [[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]];
  const TRIANGLE: [[i64; 3]; 3] = [[0, 0, 0], [3, 0, 1], [0, 3, 2]];

  fn scene(prims: &str) -> String {
    svg(&format!("Graphics3D[{{Yellow, {prims}}}, Boxed -> False]"))
  }

  /// With the inner ring collapsed onto the center (`d = 1`) the hole
  /// encloses nothing: the face is drawn exactly as the plain polygon,
  /// without the bridge stroked from a corner to the center.
  #[test]
  fn collapsed_hole_draws_the_plain_face() {
    for outline in [&SQUARE[..], &TRIANGLE[..]] {
      let plain = format!("Polygon[{}]", coords(outline));
      for d in ["1", "1.0"] {
        assert_eq!(
          scene(&perforated(outline, d)),
          scene(&plain),
          "d = {d} for {plain}"
        );
      }
    }
  }

  /// With the inner ring on the outline itself (`d = 0`) the face is
  /// enclosed twice, so the even-odd rule leaves it unfilled and only its
  /// outline is drawn — as `FaceForm[None]` draws it.
  #[test]
  fn retraced_outline_leaves_the_face_empty() {
    for outline in [&SQUARE[..], &TRIANGLE[..]] {
      let hollow = format!("FaceForm[None], Polygon[{}]", coords(outline));
      for d in ["0", "0.0"] {
        let s = scene(&perforated(outline, d));
        assert_eq!(s, scene(&hollow), "d = {d} for {hollow}");
        // Any polygon left is an unfilled outline.
        assert!(
          s.lines()
            .filter(|l| l.starts_with("<polygon"))
            .all(|l| l.contains("fill-opacity=\"0\"")),
          "face still filled: {s}"
        );
        assert!(s.contains("stroke=\"rgb(0,0,0)\""), "outline missing: {s}");
      }
    }
  }

  /// In between, the inner ring is a hole: the face stays filled but
  /// takes more pieces than the solid face to go round it.
  #[test]
  fn partial_shrink_cuts_a_hole() {
    let holed = scene(&perforated(&SQUARE, "0.5"));
    let solid = scene(&perforated(&SQUARE, "1"));
    assert!(!holed.contains("fill-opacity=\"0\""));
    assert!(polygon_count(&holed) > polygon_count(&solid));
  }
}

mod coincident_lines {
  use super::*;

  /// For every on-screen line position drawn in both colors, the color
  /// of the stroke that ends up on top. A position is a segment of a
  /// `<line>` or between consecutive points of a `<polyline>`.
  fn top_colors(svg: &str) -> Vec<String> {
    let mut last: std::collections::HashMap<String, (String, bool)> =
      std::collections::HashMap::new();
    let attr = |el: &str, name: &str| -> Option<String> {
      el.split(&format!(" {name}=\""))
        .nth(1)
        .and_then(|s| s.split('"').next())
        .map(str::to_string)
    };
    for el in svg.lines() {
      let Some(color) = attr(el, "stroke") else {
        continue;
      };
      if color != "rgb(0,0,255)" && color != "rgb(255,0,0)" {
        continue;
      }
      let segments: Vec<String> = if el.starts_with("<line ") {
        let c: Vec<String> = ["x1", "y1", "x2", "y2"]
          .iter()
          .map(|a| attr(el, a).unwrap_or_default())
          .collect();
        vec![format!("{},{} {},{}", c[0], c[1], c[2], c[3])]
      } else if el.starts_with("<polyline ") {
        let pts: Vec<&str> = el["<polyline points=\"".len()..]
          .split('"')
          .next()
          .unwrap()
          .split(' ')
          .collect();
        pts
          .windows(2)
          .map(|w| format!("{} {}", w[0], w[1]))
          .collect()
      } else {
        continue;
      };
      for key in segments {
        let entry = last.entry(key).or_insert((color.clone(), false));
        if entry.0 != color {
          entry.1 = true;
        }
        entry.0 = color.clone();
      }
    }
    last
      .into_values()
      .filter(|(_, both)| *both)
      .map(|(c, _)| c)
      .collect()
  }

  #[test]
  fn later_line_covers_an_earlier_one_at_the_same_depth() {
    // The second curve wobbles around the first by far less than a
    // pixel, so a strict depth sort would interleave the two; as with a
    // depth buffer, the later primitive must stay on top throughout.
    let out = svg(
      "Graphics3D[{Blue, Line[Table[{Cos[t], Sin[t], t/5}, {t, 0, 12, 0.1}]], \
       Red, Line[Table[{Cos[t], Sin[t], t/5} + (-1)^Round[10 t] 10^-9, \
       {t, 0, 12, 0.1}]]}, Boxed -> False]",
    );
    let tops = top_colors(&out);
    assert!(tops.len() > 50, "too few shared positions: {}", tops.len());
    assert!(
      tops.iter().all(|c| c == "rgb(255,0,0)"),
      "blue drawn over red at {} of {} positions",
      tops.iter().filter(|c| *c == "rgb(0,0,255)").count(),
      tops.len()
    );
  }

  #[test]
  fn line_along_a_polygon_border_covers_its_edges() {
    // Regression: the polygon's dark default edges were joined into runs
    // drawn after the second triangle of the polygon, while the pieces of
    // a `Line` traced along the same border went right after the first,
    // so the edges painted over most of the line.
    for opacity in ["", "Opacity[0.8], "] {
      let out = svg(&format!(
        "Graphics3D[{{{{{opacity}Polygon[{{{{-1, -1, 0}}, {{1, -1, 0}}, \
         {{1, 1, 0}}, {{-1, 1, 0}}}}]}}, Green, Line[{{{{-1, -1, 0}}, \
         {{1, -1, 0}}, {{1, 1, 0}}, {{-1, 1, 0}}, {{-1, -1, 0}}}}]}}, \
         Boxed -> False]"
      ));
      let last_edge = out
        .rfind("stroke=\"rgb(0,0,0)\"")
        .expect("no polygon edges");
      let first_line =
        out.find("stroke=\"rgb(0,255,0)\"").expect("no green line");
      assert!(
        last_edge < first_line,
        "polygon edge drawn over the line ({opacity}): {out}"
      );
    }
  }
}

mod plot_label {
  use super::*;

  /// The `font-size` of the first `<text>` element of an SVG.
  fn first_text_font_size(svg: &str) -> f64 {
    let text = &svg[svg.find("<text").expect("no <text>")..];
    let start = text.find("font-size=\"").unwrap() + "font-size=\"".len();
    let end = start + text[start..].find('"').unwrap();
    text[start..end].parse().unwrap()
  }

  #[test]
  fn short_title_keeps_the_default_size() {
    let s = svg("Graphics3D[Cuboid[], PlotLabel -> \"title\"]");
    assert_eq!(first_text_font_size(&s), 16.0, "{s}");
  }

  #[test]
  fn wide_title_shrinks_to_fit_the_picture() {
    // Regression: a title wider than the picture (a long readout `Row`)
    // was set at 16pt and clipped at both edges.
    let s = svg(
      "Graphics3D[Cuboid[], ImageSize -> 300, PlotLabel -> Row[{\
       \"energy = -2.0000, kinetic = 0.0000, potential = -2.0000 units\"}]]",
    );
    let size = first_text_font_size(&s);
    assert!((9.0..16.0).contains(&size), "font-size {size}: {s}");
  }

  #[test]
  fn explicit_font_size_is_kept() {
    let long = "a long title that is far wider than the picture it labels";
    let s = svg(&format!(
      "Graphics3D[Cuboid[], ImageSize -> 200, \
       PlotLabel -> Style[\"{long}\", 20]]"
    ));
    assert_eq!(first_text_font_size(&s), 20.0, "{s}");
  }
}

mod face_form_scope {
  use super::*;

  // `FaceForm` styles only the faces that follow it: a translucent plane
  // leaves the lines, arrows and points after it opaque.
  #[test]
  fn face_form_opacity_leaves_lines_and_points_opaque() {
    let out = svg(
      "Graphics3D[{FaceForm[{Opacity[0.6]}], \
       Polygon[{{-1, 2, 0}, {1, 2, 0}, {1, -2, 0}, {-1, -2, 0}}], \
       Line[{{2, 0, -1}, {2, 0, 1}}], Arrow[{{0, 0, -2}, {0, 0, 2}}], \
       PointSize[Large], Point[{0, 0, 0}]}, Boxed -> False]",
    );
    // Only the plane is drawn translucent.
    assert_eq!(out.matches("opacity=\"0.6\"").count(), 1, "{out}");
    assert!(out.contains("<path") && out.contains("opacity=\"0.6\""));
    for tag in ["<polyline", "<circle"] {
      let el = out.split(tag).nth(1).unwrap().split('>').next().unwrap();
      assert!(!el.contains("opacity"), "{tag}: {el}");
    }
  }

  // A `FaceForm` color does not recolor the lines either, while a plain
  // color after it recolors the lines but not the faces.
  #[test]
  fn face_form_color_applies_to_faces_only() {
    let out = svg(
      "Graphics3D[{FaceForm[Red], Line[{{0, 0, 0}, {1, 1, 1}}], Blue, \
       Line[{{1, 0, 0}, {0, 1, 1}}], Cuboid[{0, 0, 0}, {1, 1, 1}]}, \
       Lighting -> {{\"Ambient\", White}}, Boxed -> False]",
    );
    // The first line keeps the default black, the second is blue.
    assert!(out.contains("stroke=\"black\""), "{out}");
    assert!(out.contains("stroke=\"rgb(0,0,255)\""), "{out}");
    // The cuboid stays red under the later plain `Blue`.
    assert!(fills(&out).contains("255,0,0"), "{:?}", fills(&out));
    assert!(!fills(&out).contains("0,0,255"), "{:?}", fills(&out));
  }

  // A `FaceForm` that names only an opacity keeps the plain color for the
  // faces.
  #[test]
  fn face_form_opacity_keeps_plain_face_color() {
    let out = svg(
      "Graphics3D[{Red, FaceForm[Opacity[0.5]], Cuboid[]}, \
       Lighting -> {{\"Ambient\", White}}, Boxed -> False]",
    );
    assert!(fills(&out).contains("255,0,0"), "{:?}", fills(&out));
    assert!(out.contains("opacity=\"0.5\""), "{out}");
  }
}

mod arrow_setback_3d {
  use super::*;

  /// The `(x1, y1, x2, y2)` of every arrow shaft or line `<polyline>`
  /// (its first and last points).
  fn shafts(svg: &str) -> Vec<(f64, f64, f64, f64)> {
    svg
      .split("<polyline points=\"")
      .skip(1)
      .map(|el| {
        let pts: Vec<(f64, f64)> = el
          .split('"')
          .next()
          .unwrap()
          .split(' ')
          .map(|p| {
            let mut it = p.split(',').map(|v| v.parse::<f64>().unwrap());
            (it.next().unwrap(), it.next().unwrap())
          })
          .collect();
        let (a, b) = (pts[0], pts[pts.len() - 1]);
        (a.0, a.1, b.0, b.1)
      })
      .collect()
  }

  fn length(s: (f64, f64, f64, f64)) -> f64 {
    (s.2 - s.0).hypot(s.3 - s.1)
  }

  const FRAME: &str = "Point[{{-3, -3, -3}, {3, 3, 3}}]";

  // `Arrow[pts, s]` sets both ends back by `s` along the arrow; `{s1, s2}`
  // sets the tail and the tip back separately.
  #[test]
  fn positive_setback_shortens_the_arrow() {
    let arrow = |spec: &str| {
      svg(&format!(
        "Graphics3D[{{Arrow[{{{{0, 0, -2}}, {{0, 0, 2}}}}{spec}], {FRAME}}}, \
         Boxed -> False]"
      ))
    };
    let full = length(shafts(&arrow(""))[0]);
    let half = length(shafts(&arrow(", 1"))[0]);
    let tip_only = length(shafts(&arrow(", {0, 2}"))[0]);
    assert!((half / full - 0.5).abs() < 0.05, "{half} vs {full}");
    assert!((tip_only / full - 0.5).abs() < 0.05, "{tip_only} vs {full}");
    // A setback longer than the arrow leaves nothing to draw.
    assert_eq!(shafts(&arrow(", 3")), Vec::new());
  }

  // A negative setback lengthens the arrow past both of its end points.
  #[test]
  fn negative_setback_lengthens_the_arrow() {
    let arrow = |spec: &str| {
      svg(&format!(
        "Graphics3D[{{Arrow[{{{{0, 0, -1}}, {{0, 0, 1}}}}{spec}], {FRAME}}}, \
         Boxed -> False]"
      ))
    };
    let plain = arrow("");
    let long = arrow(", -1");
    let ratio = length(shafts(&long)[0]) / length(shafts(&plain)[0]);
    assert!((ratio - 2.0).abs() < 0.15, "{ratio}");
    // It keeps its head.
    assert_eq!(polygon_count(&long), polygon_count(&plain));
  }

  /// The lowest and highest screen y any black stroke reaches.
  fn black_y_extent(svg: &str) -> (f64, f64) {
    let mut ys = Vec::new();
    for el in svg.split('<').filter(|el| el.contains("stroke=\"black\"")) {
      let attr = |name: &str| {
        el.split(&format!(" {name}=\""))
          .nth(1)
          .and_then(|v| v.split('"').next())
          .map(str::to_string)
      };
      if let Some(pts) = attr("points") {
        for p in pts.split(' ') {
          ys.push(p.split(',').nth(1).unwrap().parse::<f64>().unwrap());
        }
      }
      for name in ["y1", "y2"] {
        if let Some(v) = attr(name) {
          ys.push(v.parse::<f64>().unwrap());
        }
      }
    }
    ys.iter()
      .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &y| {
        (lo.min(y), hi.max(y))
      })
  }

  // The lengthened arrow does not widen the scene's range: what reaches
  // past the box its end points fix is cut off, head and all.
  #[test]
  fn lengthened_arrow_is_cut_at_the_box() {
    let scene = |spec: &str| {
      svg(&format!(
        "Graphics3D[{{FaceForm[Opacity[0.6]], Polygon[{{{{-1, 2, 0}}, \
         {{1, 2, 0}}, {{1, -2, 0}}, {{-1, -2, 0}}}}], \
         Arrow[{{{{0, 0, -2}}, {{0, 0, 2}}}}{spec}]}}, \
         Boxed -> False, ImageSize -> {{400, 400}}]"
      ))
    };
    let plain = scene("");
    let long = scene(", -1");
    // The plane is framed the same.
    let plane = |s: &str| {
      s.split("<path d=\"")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap()
        .to_string()
    };
    assert_eq!(plane(&plain), plane(&long));
    // The shaft runs to the edges of the box, but no head is drawn.
    let (lo, hi) = black_y_extent(&long);
    let (plain_lo, plain_hi) = black_y_extent(&plain);
    assert!((lo - plain_lo).abs() < 2.0 && (hi - plain_hi).abs() < 2.0);
    assert!(plain.contains("<polygon"), "{plain}");
    assert!(!long.contains("<polygon"), "{long}");
  }

  // Regression: an arrow lengthened only a little past an explicit
  // `PlotRange` keeps its heads. Wolfram cuts a head by the box like any
  // other geometry, so a head mostly inside the box is still drawn; Woxi
  // dropped every head whose tip left the box.
  #[test]
  fn slightly_lengthened_arrow_keeps_its_heads() {
    let scene = |spec: &str| {
      svg(&format!(
        "Graphics3D[{{Arrowheads[{{-0.04, 0.04}}], \
         Arrow[{{{{-2, 0, 0}}, {{2, 0, 0}}}}{spec}], \
         Arrow[{{{{-0.5, -2, -1}}, {{0.5, 2, -1}}}}{spec}]}}, \
         PlotRange -> 2, ImageSize -> {{400, 400}}]"
      ))
    };
    let plain = scene("");
    assert_eq!(polygon_count(&plain), 4, "{plain}");
    for spec in [", -0.04", ", {-0.1, -0.1}"] {
      let long = scene(spec);
      assert_eq!(polygon_count(&long), 4, "{spec}: {long}");
    }
  }

  // The same holds for an arrow whose tip lies just past the box without
  // any setback, while a head far outside the box is still cut away.
  #[test]
  fn head_is_kept_while_mostly_inside_the_box() {
    let scene = |end: &str| {
      svg(&format!(
        "Graphics3D[Arrow[{{{{0, 0, 0}}, {{{end}, 0, 0}}}}], \
         PlotRange -> 1, ImageSize -> {{400, 400}}]"
      ))
    };
    assert_eq!(polygon_count(&scene("1.02")), 1);
    assert_eq!(polygon_count(&scene("1.5")), 0);
  }

  // The setback follows the arrow through a rotation.
  #[test]
  fn setback_survives_rotate() {
    let out = svg(&format!(
      "Graphics3D[{{Rotate[Arrow[{{{{0, 0, -1}}, {{0, 0, 1}}}}, -1], Pi/2, \
       {{1, 0, 0}}], {FRAME}}}, Boxed -> False]"
    ));
    let plain = svg(&format!(
      "Graphics3D[{{Rotate[Arrow[{{{{0, 0, -2}}, {{0, 0, 2}}}}], Pi/2, \
       {{1, 0, 0}}], {FRAME}}}, Boxed -> False]"
    ));
    let (a, b) = (shafts(&out)[0], shafts(&plain)[0]);
    assert!((length(a) - length(b)).abs() < 1.0, "{a:?} vs {b:?}");
  }
}

mod tube_spline_radius {
  use super::*;

  /// Regression: a single radius written as the spline's second argument
  /// (`Tube[BSplineCurve[pts, r]]`) is the tube's radius, as a radius list
  /// there already was; Woxi drew such a tube at the thin default radius.
  #[test]
  fn radius_in_the_curve_sets_the_tube_radius() {
    let scene = |tube: &str| {
      svg(&format!(
        "Graphics3D[{{{tube}}}, PlotRange -> {{{{-3, 3}}, {{-3, 3}},          {{-3, 3}}}}]"
      ))
    };
    let pts = "{{-2, 0, 0}, {-1, 1, 0}, {1, -1, 1}, {2, 0, 0}}";
    for radius in ["0.5", "1/4", "0.1"] {
      let inside = scene(&format!("Tube[BSplineCurve[{pts}, {radius}]]"));
      let outside = scene(&format!("Tube[BSplineCurve[{pts}], {radius}]"));
      assert_eq!(inside, outside, "{radius}");
    }
    assert_ne!(
      scene(&format!("Tube[BSplineCurve[{pts}, 0.5]]")),
      scene(&format!("Tube[BSplineCurve[{pts}]]"))
    );
    // The tube's own radius wins over one in the curve.
    assert_eq!(
      scene(&format!("Tube[BSplineCurve[{pts}, 0.5], 0.2]")),
      scene(&format!("Tube[BSplineCurve[{pts}], 0.2]"))
    );
    // An option after the points is not a radius.
    assert_ne!(
      scene(&format!("Tube[BSplineCurve[{pts}, SplineDegree -> 2]]")),
      scene(&format!(
        "Tube[BSplineCurve[{pts}, SplineDegree -> 2], 0.5]"
      ))
    );
  }
}

mod surface_outlines_and_meshes {
  use super::*;

  /// The end points of every `<line>` stroked in `stroke`, as written.
  fn line_ends(svg: &str, stroke: &str) -> Vec<[(String, String); 2]> {
    svg
      .split("<line ")
      .skip(1)
      .filter_map(|l| l.split("/>").next())
      .filter(|l| l.contains(&format!("stroke=\"{stroke}\"")))
      .filter_map(|l| {
        let attr = |k: &str| -> Option<String> {
          Some(
            l.split(&format!("{k}=\""))
              .nth(1)?
              .split('"')
              .next()?
              .into(),
          )
        };
        Some([(attr("x1")?, attr("y1")?), (attr("x2")?, attr("y2")?)])
      })
      .collect()
  }

  /// The corners of every `<polygon>`.
  fn polygon_corners(svg: &str) -> Vec<Vec<(f64, f64)>> {
    svg
      .split("<polygon points=\"")
      .skip(1)
      .filter_map(|s| s.split('"').next())
      .map(|pts| {
        pts
          .split(' ')
          .filter_map(|p| {
            let (x, y) = p.split_once(',')?;
            Some((x.parse().ok()?, y.parse().ok()?))
          })
          .collect()
      })
      .collect()
  }

  // Wolfram outlines a `BSplineSurface` along its open rim in its
  // `EdgeForm`, and `EdgeForm[None]` leaves it bare. Woxi drew no rim at
  // all, so the curved edges of the surface faded into the background.
  #[test]
  fn bspline_surface_rim_follows_edge_form() {
    let scene = |edge: &str| {
      svg(&format!(
        "Graphics3D[{{{edge}BSplineSurface[Table[{{i, j, Sin[i] Cos[j]}}, \
         {{i, 0, 3}}, {{j, 0, 3}}]]}}, Boxed -> False]"
      ))
    };
    let red = scene("EdgeForm[Red], ");
    assert!(red.contains("rgb(255,0,0)"), "a red rim: {red}");
    let bare = scene("EdgeForm[None], ");
    assert!(!bare.contains("rgb(255,0,0)"));
    assert_ne!(scene(""), bare, "the default EdgeForm draws a rim");
  }

  // A `BSplineSurface` was sampled on a fixed 24 × 24 grid whatever the
  // size of its control grid, so a grid with dozens of control points
  // along one parameter got about one sample per polynomial span and was
  // drawn as a crumpled strip of large flat facets. The sampling now
  // follows the number of spans along each parameter.
  #[test]
  fn bspline_surface_sampling_follows_the_control_grid() {
    let facets = |cols: usize| {
      let s = svg(&format!(
        "Graphics3D[{{EdgeForm[], BSplineSurface[Table[{{i, j/10, \
         Sin[i] Cos[j]}}, {{i, 4}}, {{j, {cols}}}]]}}, Boxed -> False]"
      ));
      s.matches("<polygon").count()
    };
    let short = facets(4);
    let long = facets(40);
    assert!(
      long > 3 * short,
      "a 4 × 40 grid needs more facets than a 4 × 4 one: {long} vs {short}"
    );
  }

  /// The horizontal and vertical extent, in pixels, of the facets of a
  /// `BSplineSurface` over the control grid `{i, j, 0}` (`i`, `j` from 0
  /// to 3) seen from above, as fractions of the full plot range.
  fn bspline_surface_extent(opts: &str) -> ((f64, f64), (f64, f64)) {
    let s = svg(&format!(
      "Graphics3D[{{EdgeForm[], BSplineSurface[Table[{{i, j, 0}}, \
       {{i, 0, 3}}, {{j, 0, 3}}]{opts}]}}, \
       PlotRange -> {{{{0, 3}}, {{0, 3}}, {{-1, 1}}}}, \
       ViewPoint -> {{0, 0, Infinity}}, Boxed -> False, ImageSize -> 300]"
    ));
    let corners: Vec<(f64, f64)> =
      polygon_corners(&s).into_iter().flatten().collect();
    assert!(!corners.is_empty(), "{s}");
    let span = |f: fn(&(f64, f64)) -> f64| {
      let lo = corners.iter().map(f).fold(f64::INFINITY, f64::min);
      let hi = corners.iter().map(f).fold(f64::NEG_INFINITY, f64::max);
      (lo / 300.0, hi / 300.0)
    };
    (span(|p| p.0), span(|p| p.1))
  }

  fn close_to(actual: (f64, f64), expected: (f64, f64)) -> bool {
    (actual.0 - expected.0).abs() < 0.02 && (actual.1 - expected.1).abs() < 0.02
  }

  // `BSplineSurface` ignored its spline options and always drew a clamped
  // cubic surface through the corners of its control grid. A uniform
  // cubic on four points, unclamped, covers only its middle span: a third
  // of the grid along that direction.
  #[test]
  fn bspline_surface_honors_unclamped_knots() {
    let (x, y) = bspline_surface_extent("");
    assert!(
      close_to(x, (0.0, 1.0)) && close_to(y, (0.0, 1.0)),
      "{x:?} {y:?}"
    );
    let (x, y) = bspline_surface_extent(", SplineKnots -> \"Unclamped\"");
    let third = (1.0 / 3.0, 2.0 / 3.0);
    assert!(close_to(x, third) && close_to(y, third), "{x:?} {y:?}");
  }

  // A pair of values sets each direction on its own: the rows (`x` here)
  // unclamped cubic, the columns clamped and linear.
  #[test]
  fn bspline_surface_options_per_direction() {
    let (x, y) = bspline_surface_extent(
      ", SplineDegree -> {3, 1}, SplineKnots -> {\"Unclamped\", \"Clamped\"}",
    );
    assert!(
      close_to(x, (1.0 / 3.0, 2.0 / 3.0)) && close_to(y, (0.0, 1.0)),
      "{x:?} {y:?}"
    );
    // An explicit knot vector for one direction, clamped and linear,
    // reaches both ends of the grid; the other direction is unclamped.
    let (x, y) = bspline_surface_extent(
      ", SplineDegree -> {1, 3}, SplineKnots -> {{0, 0, 1, 2, 3, 3}, \"Unclamped\"}",
    );
    assert!(
      close_to(x, (0.0, 1.0)) && close_to(y, (1.0 / 3.0, 2.0 / 3.0)),
      "{x:?} {y:?}"
    );
  }

  // `SplineClosed -> {True, False}` closes the surface along its rows: it
  // runs from the last row of control points back toward the first, so it
  // no longer reaches the first and last rows themselves.
  #[test]
  fn bspline_surface_closed_in_one_direction() {
    let (x, y) = bspline_surface_extent(", SplineClosed -> {True, False}");
    assert!(x.0 > 0.1 && x.1 < 0.9, "{x:?}");
    assert!(close_to(y, (0.0, 1.0)), "{y:?}");
  }

  // A single span is smooth with far fewer facets than the floor a long
  // surface needs: a tube pieced together from sixty one-span patches
  // exported a 22 MB picture.
  #[test]
  fn one_span_bspline_surface_stays_light() {
    let s = svg(
      "Graphics3D[{EdgeForm[], BSplineSurface[Table[{i, j, i j}, \
       {i, 0, 3}, {j, 0, 2}], SplineDegree -> {3, 2}, \
       SplineKnots -> \"Unclamped\"]}, Boxed -> False]",
    );
    let n = polygon_count(&s);
    assert!(n > 50 && n < 300, "{n}");
  }

  // A torus is closed: it has no rim to outline.
  #[test]
  fn closed_surfaces_have_no_rim() {
    let red = svg("Graphics3D[{EdgeForm[Red], Torus[]}, Boxed -> False]");
    assert!(!red.contains("rgb(255,0,0)"), "{red}");
  }

  // A contour level passing exactly through a sample point collapsed the
  // marching-tetrahedra crossings onto that point. The zero-area triangles
  // left behind were drawn as stray strokes across the surface.
  #[test]
  fn contour_surfaces_have_no_degenerate_triangles() {
    let s = svg(
      "ListContourPlot3D[Table[x^2 + y^2 + z^2, {x, -1, 1, 0.25}, \
       {y, -1, 1, 0.25}, {z, -1, 1, 0.25}], Contours -> {0.5}, Mesh -> None]",
    );
    let corners = polygon_corners(&s);
    assert!(corners.len() > 100, "{s}");
    let degenerate = corners
      .iter()
      .filter(|p| {
        p.len() == 3 && (p[0] == p[1] || p[1] == p[2] || p[0] == p[2])
      })
      .count();
    assert_eq!(degenerate, 0, "{s}");
  }

  // With a `RegionFunction`, the default mesh lines of Plot3D run on to the
  // rim where the region cuts the surface, as in Wolfram, instead of
  // stopping at the last sample inside the region.
  #[test]
  fn plot3d_mesh_lines_run_to_the_region_cut() {
    let s = svg(
      "Plot3D[x^2 + y^2, {x, -2, 2}, {y, -2, 2}, \
       RegionFunction -> (#1^2 + #2^2 <= 4 &), PlotPoints -> 20, \
       MaxRecursion -> 1]",
    );
    let rim: std::collections::HashSet<(String, String)> =
      line_ends(&s, "rgb(0,0,0)").into_iter().flatten().collect();
    let meeting = line_ends(&s, "#000000a0")
      .into_iter()
      .flatten()
      .filter(|p| rim.contains(p))
      .count();
    // About 60 mesh lines end on the rim; only the few whose last sample
    // happened to lie on the circle met it before.
    assert!(meeting >= 40, "{meeting} mesh line ends on the rim: {s}");
  }

  // Where the plotted function stops being real, Plot3D cuts the surface
  // along the edge of its domain, as Wolfram does. Dropping every sampling
  // cell with an undefined corner left a jagged staircase short of it.
  // Wolfram's edge points overshoot the circle by ~4e-5 (with z = 0) while
  // Woxi's lie on or inside it, so only their distance to it is asserted.
  #[test]
  fn plot3d_surface_runs_to_the_edge_of_the_real_domain() {
    assert_eq!(
      interpret(
        "g = Plot3D[Sqrt[1 - x^2 - y^2], {x, -2, 2}, {y, -2, 2}, \
         Mesh -> None]; \
         p = Cases[g, GraphicsComplex[pts_, ___] :> pts, Infinity][[1]]; \
         r = Norm[Most[#]] & /@ p; \
         {Abs[Max[r] - 1] < 10^-3, Count[r, v_ /; v > 0.99] > 20}"
      )
      .unwrap(),
      "{True, True}"
    );
    // The standalone render outlines that edge like any other boundary.
    let s = svg(
      "Plot3D[Sqrt[1 - x^2 - y^2], {x, -2, 2}, {y, -2, 2}, Mesh -> None, \
       BoundaryStyle -> Blue]",
    );
    assert!(line_ends(&s, "rgb(0,0,255)").len() > 20, "{s}");
  }

  // A sampling cell that the edge of the real domain crosses is split
  // before it is cut there, so the pieces along the rim are finer than
  // the grid (a step of 4/50 here). With whole cells cut, a surface that
  // turns vertical at its rim (a square root whose radicand vanishes)
  // got a sawtooth silhouette, while Wolfram's rim stays smooth.
  #[test]
  fn plot3d_refines_the_cells_at_the_edge_of_the_real_domain() {
    assert_eq!(
      interpret(
        "g = Plot3D[Sqrt[1 - x^2 - y^2], {x, -2, 2}, {y, -2, 2}, \
         Mesh -> None]; \
         {p, polys} = First[Cases[g, GraphicsComplex[pts_, prims_, ___] :> \
           {pts, Cases[prims, Polygon[i_] :> i, Infinity]}, Infinity]]; \
         polys = Join @@ (If[VectorQ[#, IntegerQ], {#}, #] & /@ polys); \
         xy[i_] := Most[p[[i]]]; \
         rim = Select[polys, AnyTrue[#, Norm[xy[#]] > 0.999 &] &]; \
         side[q_] := Max[Norm /@ (xy /@ q - xy /@ RotateLeft[q])]; \
         {Length[rim] > 500, Max[side /@ rim] < 0.08}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  // A `RegionFunction` and the function's own domain cut the same surface.
  #[test]
  fn plot3d_region_function_and_real_domain_both_cut_the_surface() {
    assert_eq!(
      interpret(
        "g = Plot3D[Sqrt[1 - x^2 - y^2], {x, -2, 2}, {y, -2, 2}, \
         Mesh -> None, RegionFunction -> Function[{x, y, z}, x > 0]]; \
         p = Cases[g, GraphicsComplex[pts_, ___] :> pts, Infinity][[1]]; \
         r = Norm[Most[#]] & /@ p; \
         {Abs[Max[r] - 1] < 10^-3, Min[p[[All, 1]]] >= 0}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  // Wolfram's ListPlot3D cuts each grid cell along its diagonal from
  // `(i, j)` to `(i + 1, j + 1)`. From the default `ViewPoint ->
  // {1.3, -2.4, 2}` that diagonal joins the leftmost and the rightmost
  // corner of a cell on screen; Woxi cut along the other one, from the
  // topmost to the bottommost corner.
  #[test]
  fn list_plot3d_cuts_cells_along_the_rising_diagonal() {
    let s = svg("ListPlot3D[{{0, 0}, {0, 1}}, Mesh -> All, MeshStyle -> Blue]");
    let num = |v: &String| v.parse::<f64>().unwrap();
    let lines: Vec<[(f64, f64); 2]> = line_ends(&s, "rgb(0,0,255)")
      .iter()
      .map(|[a, b]| [(num(&a.0), num(&a.1)), (num(&b.0), num(&b.1))])
      .collect();
    assert_eq!(lines.len(), 5, "four sides and a diagonal: {s}");
    let xs: Vec<f64> = lines.iter().flatten().map(|p| p.0).collect();
    let left = xs.iter().copied().fold(f64::INFINITY, f64::min);
    let right = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
      lines.iter().any(|[a, b]| {
        let mut ends = [a.0, b.0];
        ends.sort_by(f64::total_cmp);
        ends == [left, right]
      }),
      "{s}"
    );
  }

  // The default mesh lines of ListPlot3D lie on the triangles the surface
  // is drawn as: a line crossing a cell bends where it crosses the cell's
  // diagonal. Drawn straight across the cell, a line dipped under one of
  // the two triangles, which hid stretches of it.
  #[test]
  fn list_plot3d_mesh_lines_bend_at_the_cell_diagonal() {
    let s = svg("ListPlot3D[{{0, 0}, {0, 1}}]");
    // 17 lines each way, the 15 inner ones in two pieces each.
    assert_eq!(s.matches("stroke=\"#000000a0\"").count(), 64, "{s}");
  }

  // ParametricPlot3D normalizes its box to ±BoxRatios and looks at it
  // from |ViewPoint| times that box, so scaling the surface changes
  // nothing on screen — its shading included. The lights used to judge
  // which side of a facet faces the eye from the default camera's eye,
  // which stood inside the box of a torus of radius 3 and lit much of it
  // from behind (dark, toothed patches).
  #[test]
  fn parametric_plot3d_shading_does_not_depend_on_scale() {
    let stops = |k: u32| -> Vec<String> {
      let s = svg(&format!(
        "ParametricPlot3D[{k} {{(2 + Cos[v]) Cos[u], (2 + Cos[v]) Sin[u], \
         Sin[v]}}, {{u, 0, 2 Pi}}, {{v, 0, 2 Pi}}, PlotPoints -> 10, \
         MaxRecursion -> 0, Mesh -> None, Axes -> False]"
      ));
      s.split("stop-color=\"")
        .skip(1)
        .filter_map(|r| r.split('"').next().map(str::to_string))
        .collect()
    };
    let (small, large) = (stops(1), stops(10));
    assert_ne!(small, Vec::<String>::new());
    assert_eq!(small, large);
  }

  // ParametricPlot3D draws each grid cell as two triangles cut along the
  // diagonal from (i + 1, j) to (i, j + 1); a mesh line between two grid
  // rows bends where it crosses that diagonal so it stays on the
  // triangles. Straight across a twisted cell (a Möbius strip) it dipped
  // under one of them, which hid stretches of it.
  #[test]
  fn parametric_plot3d_mesh_lines_bend_at_the_cell_diagonal() {
    let s = svg(
      "ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 1}, PlotPoints -> 2, \
       MaxRecursion -> 0]",
    );
    assert_eq!(polygon_count(&s), 2, "{s}");
    // 17 lines each way, the 15 inner ones in two pieces each.
    assert_eq!(s.matches("stroke=\"#000000a0\"").count(), 64, "{s}");
  }

  // `PlotPoints -> n` with `MaxRecursion -> r` samples ParametricPlot3D
  // more finely than `PlotPoints` alone, up to `(n - 1) 2^r` cells per
  // direction, as Wolfram's adaptive sampler may. `MaxRecursion` was
  // ignored whenever `PlotPoints` was given.
  #[test]
  fn parametric_plot3d_max_recursion_refines_the_grid() {
    let count = |r: u32| {
      polygon_count(&svg(&format!(
        "ParametricPlot3D[{{Cos[u], Sin[u], v}}, {{u, 0, 2}}, {{v, 0, 1}}, \
         PlotPoints -> 10, MaxRecursion -> {r}, Mesh -> None]"
      )))
    };
    let (coarse, fine) = (count(0), count(1));
    assert!(fine >= 3 * coarse, "{coarse} vs {fine}");
  }
}

/// `PlotRangePadding`: Wolfram's 3D plots pad an automatic range by
/// `Scaled[0.02]` (`ParametricPlot3D` by `Scaled[0.05]`), measured as a
/// fraction of the *padded* width, and `Scaled` coordinates are fractions
/// of that padded box.
mod range_padding {
  use super::*;

  /// The `<polygon>` vertices of an SVG, as `(x, y)` pairs.
  fn polygon_points(svg: &str) -> Vec<(f64, f64)> {
    svg
      .split("<polygon points=\"")
      .skip(1)
      .flat_map(|s| {
        s.split('"')
          .next()
          .unwrap()
          .split_whitespace()
          .filter_map(|p| {
            let (x, y) = p.split_once(',')?;
            Some((x.parse().ok()?, y.parse().ok()?))
          })
          .collect::<Vec<_>>()
      })
      .collect()
  }

  /// The end points of an SVG's `<line>` elements.
  fn line_ends(svg: &str) -> Vec<(f64, f64)> {
    let attr = |tag: &str, name: &str| -> Option<f64> {
      tag
        .split(&format!(" {name}=\""))
        .nth(1)?
        .split('"')
        .next()?
        .parse()
        .ok()
    };
    svg
      .split("<line")
      .skip(1)
      .flat_map(|s| {
        let tag = s.split('>').next().unwrap();
        [
          attr(tag, "x1").zip(attr(tag, "y1")),
          attr(tag, "x2").zip(attr(tag, "y2")),
        ]
      })
      .flatten()
      .collect()
  }

  #[test]
  fn plot3d_spells_out_its_padding() {
    clear_state();
    assert_eq!(
      interpret(
        "PlotRangePadding /. Options[Plot3D[x y, {x, 0, 1}, {y, 0, 1}, \
         PlotPoints -> 3]]"
      )
      .unwrap(),
      "{Scaled[0.02], Scaled[0.02], Scaled[0.02]}"
    );
    // An explicit vertical range is not padded.
    assert_eq!(
      interpret(
        "PlotRangePadding /. Options[Plot3D[x y, {x, 0, 1}, {y, 0, 1}, \
         PlotRange -> {0, 2}, PlotPoints -> 3]]"
      )
      .unwrap(),
      "{Scaled[0.02], Scaled[0.02], Automatic}"
    );
  }

  /// The box reaches past the surface, so a tick at the extreme of the
  /// data (`-1.0` for `Sin[x + y^2]`, whose minimum is just above -1) still
  /// falls on the box. Regression: the box ended at the data's extent and
  /// the tick was dropped.
  #[test]
  fn plot3d_box_keeps_the_extreme_ticks() {
    let s = svg(
      "Plot3D[Sin[x + y^2], {x, -3, 3}, {y, -2, 2}, PlotPoints -> 20, \
       MaxRecursion -> 1]",
    );
    let labels: Vec<&str> = s
      .split("</text>")
      .filter_map(|t| t.rsplit('>').next())
      .collect();
    assert!(
      labels
        .iter()
        .any(|l| l.ends_with("1.0") && !l.starts_with('1')),
      "{labels:?}"
    );
  }

  /// A flat surface at height `c` is boxed in `{c - |c|, c + |c|}`, as in
  /// wolframscript (`{0, 2}` for `c = 1`). Regression: `{c - 1/2, c + 1/2}`.
  #[test]
  fn plot3d_flat_surface_range() {
    let s = svg("Plot3D[1, {x, 0, 1}, {y, 0, 1}, PlotPoints -> 3]");
    let labels: Vec<&str> = s
      .split("</text>")
      .filter_map(|t| t.rsplit('>').next())
      .collect();
    assert!(
      labels.contains(&"2.0") && labels.contains(&"1.5"),
      "{labels:?}"
    );
  }

  #[test]
  fn field_and_slice_plots_pad_their_explicit_range() {
    clear_state();
    for plot in [
      "SliceDensityPlot3D[x + y + z, \"CenterPlanes\", {x, -1, 1}, \
       {y, -1, 1}, {z, -1, 1}, PlotPoints -> 5]",
      "StreamPlot3D[{-y, x, 0.2}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, \
       StreamPoints -> 4]",
      "VectorPlot3D[{-y, x, z}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, \
       VectorPoints -> 3]",
    ] {
      assert_eq!(
        interpret(&format!("PlotRangePadding /. Options[{plot}]")).unwrap(),
        "Scaled[0.02]",
        "{plot}"
      );
    }
  }

  #[test]
  fn parametric_plot3d_pads_its_surface_by_five_percent() {
    clear_state();
    assert_eq!(
      interpret(
        "PlotRangePadding /. Options[ParametricPlot3D[{u, v, u v}, \
         {u, 0, 1}, {v, 0, 1}, PlotPoints -> 3]]"
      )
      .unwrap(),
      "{{Scaled[0.05], Scaled[0.05]}, {Scaled[0.05], Scaled[0.05]}, \
       {Scaled[0.05], Scaled[0.05]}}"
    );
  }

  /// `Scaled[{0, 0, 0}]` … `Scaled[{1, 1, 0}]` is the floor of the padded
  /// box: its corners are the corners of the drawn box. Regression: they
  /// were fractions of the unpadded range, inside the box.
  #[test]
  fn scaled_points_are_fractions_of_the_padded_box() {
    let s = svg(
      "Graphics3D[{Cuboid[], Polygon[{Scaled[{0, 0, 0}], \
       Scaled[{1, 0, 0}], Scaled[{1, 1, 0}], Scaled[{0, 1, 0}]}]}, \
       Axes -> False]",
    );
    let corners = line_ends(&s);
    let on_box_corner = |p: &(f64, f64)| {
      corners
        .iter()
        .any(|c| (c.0 - p.0).abs() < 0.2 && (c.1 - p.1).abs() < 0.2)
    };
    let mut hits: Vec<(i64, i64)> = polygon_points(&s)
      .iter()
      .filter(|p| on_box_corner(p))
      .map(|p| (p.0.round() as i64, p.1.round() as i64))
      .collect();
    hits.sort_unstable();
    hits.dedup();
    assert!(hits.len() >= 4, "{hits:?}\n{s}");
  }

  /// A 3D bar chart's invisible base slab is 0.024 high whatever the
  /// values. Regression: it grew with the tallest bar.
  #[test]
  fn bar_chart3d_base_slab_is_fixed_height() {
    clear_state();
    assert_eq!(
      interpret(
        "Cases[BarChart3D[{10, 20}], Cuboid[{_, _, z0_}, {_, _, z1_}] :> \
         {z0, z1}, Infinity]"
      )
      .unwrap(),
      "{{0, 0.024}}"
    );
    assert_eq!(
      interpret(
        "Cases[BarChart3D[{-5, 2}], Cuboid[{_, _, z0_}, {_, _, z1_}] :> \
         {z0, z1}, Infinity]"
      )
      .unwrap(),
      "{{-0.02, 0.024}}"
    );
  }

  /// `RectangleChart3D` stands its blocks on the same backdrop as
  /// `BarChart3D`: a beveled floor and back wall in `Scaled` coordinates,
  /// over the invisible base slab. Regression: it had neither.
  #[test]
  fn rectangle_chart3d_has_the_chart_backdrop() {
    clear_state();
    assert_eq!(
      interpret(
        "g = RectangleChart3D[{{1, 2, 3}, {2, 1, 2}, {3, 3, 1}}]; \
         {Length[Cases[g, Polygon[{__Scaled}, ___], Infinity]], \
         Cases[g, Cuboid[a_, b_] :> {a, b}, Infinity]}"
      )
      .unwrap(),
      "{12, {{{-0.30970000000000003, -0.75, 0}, {6.5037, 3.75, 0.024}}}}"
    );
  }

  /// `VectorPlot3D` sizes its heads as Wolfram does: `Arrowheads` of `0.3`
  /// times the longest arrow (as a fraction of the box side) and tubes a
  /// twentieth of that arrow thick, drawn by the `Arrow[Tube[…]]` renderer
  /// (0.0491 and 0.0164 for `VectorPoints -> 4`).
  #[test]
  fn vector_plot3d_arrowheads_follow_the_longest_arrow() {
    clear_state();
    assert_eq!(
      interpret(
        "g = VectorPlot3D[{-y, x, z}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, \
         VectorPoints -> 4]; \
         {Max[Abs[Cases[g, Arrowheads[{{s_, _}}, ___] :> s, Infinity] - \
         0.27/5.5]] < 10^-9, Max[Abs[Cases[g, Tube[_, r_] :> r, Infinity] - \
         0.09/5.5]] < 10^-9, MemberQ[g, CapForm[\"Butt\"], Infinity]}"
      )
      .unwrap(),
      "{True, True, True}"
    );
  }

  /// A `Graphics3D` `Text` label whose inline box notation hangs limits on
  /// a large operator is drawn as the same laid-out picture the 2D `Text`
  /// uses (a tall sign with its limits at its ends), in the label's color
  /// and size, while other labels of the scene stay plain text.
  #[test]
  fn text3d_large_operator_limits_are_laid_out() {
    clear_state();
    let svg = interpret(
      r#"ExportString[Graphics3D[{Red, Text[Row[{"volume = ", "\!\(\*SubsuperscriptBox[\(\[Integral]\), \(0\), \(h\)]\)", Style["A", Italic], Style[" dy", Italic]}], {0, 0, 1}], Text[Row[{"n = ", "\!\(\*SubscriptBox[\(x\), \(1\)]\)"}], {0, 0, 0}]}, BaseStyle -> 20], "SVG"]"#,
    )
    .unwrap();
    let at = svg.find("<svg x=").expect("embedded label picture");
    let picture = &svg[at..at + svg[at..].find("</svg>").unwrap()];
    assert!(
      picture.contains("<path d=\"M "),
      "no sign stroke: {picture}"
    );
    assert!(picture.contains("rgb(255,0,0)"), "{picture}");
    assert!(picture.contains("font-size=\"20.0\""), "{picture}");
    for part in [">volume = </text>", ">h</text>", ">0</text>", "> dy</text>"] {
      assert!(picture.contains(part), "{part} missing in {picture}");
    }
    assert_eq!(svg.matches("<svg x=").count(), 1, "{svg}");
    assert!(
      svg.contains(">n = <tspan font-style=\"italic\">x</tspan><tspan"),
      "{svg}"
    );
  }
}

/// A `Point` in a `Graphics3D` without a `PointSize` takes Wolfram's 3D
/// default, `PointSize[0.01]` of the picture's width.
mod default_point_size {
  use super::*;

  fn first_radius(svg: &str) -> f64 {
    svg
      .split("<circle")
      .nth(1)
      .and_then(|s| s.split(" r=\"").nth(1))
      .and_then(|s| s.split('"').next())
      .and_then(|r| r.parse().ok())
      .unwrap_or_else(|| panic!("no circle in {svg}"))
  }

  #[test]
  fn scales_with_the_image_width() {
    for width in [200.0, 360.0, 600.0] {
      let s = svg(&format!(
        "Graphics3D[Point[{{{{0, 0, 0}}, {{1, 1, 1}}}}], ImageSize -> {width}]"
      ));
      let r = first_radius(&s);
      assert!((r - 0.005 * width).abs() < 0.02, "{width}: r = {r}");
    }
  }

  #[test]
  fn uses_the_shorter_side_of_a_wide_pinned_picture() {
    let s = svg(
      "Graphics3D[{Red, Point[{{0, 0, 0}, {1, 1, 1}}]}, \
       ImageSize -> {500, 400}]",
    );
    assert!((first_radius(&s) - 2.0).abs() < 0.02, "{s}");
  }

  #[test]
  fn an_explicit_point_size_still_wins() {
    let s = svg(
      "Graphics3D[{PointSize[0.03], Point[{{0, 0, 0}, {1, 1, 1}}]}, \
       ImageSize -> 400]",
    );
    assert!((first_radius(&s) - 6.0).abs() < 0.02, "{s}");
  }
}

/// `ParametricPlot3D` records its `PlotRange` and `PlotRangePadding` axis
/// by axis, as wolframscript does: an automatic axis resolved to the
/// surface's extent and padded by `Scaled[0.05]`, an `All` one kept as
/// `All` and padded, an explicit one as given and unpadded. A `Show` led by
/// the plot frames that box.
mod parametric_plot_range_all {
  use super::*;

  const SCALED: &str = "{Scaled[0.05], Scaled[0.05]}";

  fn recorded(options: &str) -> String {
    interpret(&format!(
      "Options[ParametricPlot3D[{{s, t, 2 s t}}, {{s, 0, 1}}, {{t, 0, 1}}\
       {options}], {{PlotRange, PlotRangePadding}}]"
    ))
    .unwrap()
  }

  #[test]
  fn resolves_the_range_and_records_the_padding() {
    clear_state();
    for spec in ["", ", PlotRange -> Automatic"] {
      assert_eq!(
        recorded(spec),
        format!(
          "{{PlotRange -> {{{{0., 1.}}, {{0., 1.}}, {{0., 2.}}}}, \
           PlotRangePadding -> {{{SCALED}, {SCALED}, {SCALED}}}}}"
        )
      );
    }
    assert_eq!(
      recorded(", PlotRange -> All"),
      format!(
        "{{PlotRange -> {{All, All, All}}, \
         PlotRangePadding -> {{{SCALED}, {SCALED}, {SCALED}}}}}"
      )
    );
  }

  #[test]
  fn an_explicit_range_stays_unpadded() {
    clear_state();
    assert_eq!(
      interpret(
        "Options[ParametricPlot3D[{s, t, s t}, {s, 0, 1}, {t, 0, 1}, \
         PlotRange -> {{0, 2}, {0, 2}, {0, 2}}], \
         {PlotRange, PlotRangePadding}]"
      )
      .unwrap(),
      "{PlotRange -> {{0, 2}, {0, 2}, {0, 2}}, \
       PlotRangePadding -> {{0, 0}, {0, 0}, {0, 0}}}"
    );
  }

  #[test]
  fn each_axis_is_padded_by_its_own_kind() {
    clear_state();
    assert_eq!(
      recorded(", PlotRange -> {All, {0, 1}, Automatic}"),
      format!(
        "{{PlotRange -> {{All, {{0, 1}}, {{0., 2.}}}}, \
         PlotRangePadding -> {{{SCALED}, {{0, 0}}, {SCALED}}}}}"
      )
    );
    // A bare number is a symmetric range; a single pair is the vertical
    // range, recorded for the other axes too, which stay padded; two pairs
    // are the horizontal ranges.
    assert_eq!(
      recorded(", PlotRange -> 3"),
      "{PlotRange -> {{-3, 3}, {-3, 3}, {-3, 3}}, \
       PlotRangePadding -> {{0, 0}, {0, 0}, {0, 0}}}"
    );
    assert_eq!(
      recorded(", PlotRange -> {0, 1/2}"),
      format!(
        "{{PlotRange -> {{{{0, 1/2}}, {{0, 1/2}}, {{0, 1/2}}}}, \
         PlotRangePadding -> {{{SCALED}, {SCALED}, {{0, 0}}}}}}"
      )
    );
    assert_eq!(
      recorded(", PlotRange -> {{0, 1/2}, {0, 1/2}}"),
      format!(
        "{{PlotRange -> {{{{0, 1/2}}, {{0, 1/2}}, {{0., 2.}}}}, \
         PlotRangePadding -> {{{{0, 0}}, {{0, 0}}, {SCALED}}}}}"
      )
    );
  }

  #[test]
  fn an_explicit_padding_is_spelled_out_per_side() {
    clear_state();
    assert_eq!(
      recorded(", PlotRangePadding -> {1, {1, 2}, Automatic}"),
      format!(
        "{{PlotRange -> {{{{0., 1.}}, {{0., 1.}}, {{0., 2.}}}}, \
         PlotRangePadding -> {{{{1, 1}}, {{1, 2}}, {SCALED}}}}}"
      )
    );
    assert_eq!(
      recorded(
        ", PlotRange -> {{0, 2}, {0, 2}, {0, 2}}, PlotRangePadding -> None"
      ),
      "{PlotRange -> {{0, 2}, {0, 2}, {0, 2}}, \
       PlotRangePadding -> {{None, None}, {None, None}, {None, None}}}"
    );
  }

  #[test]
  fn a_space_curve_records_its_range_too() {
    clear_state();
    assert_eq!(
      interpret(
        "Options[ParametricPlot3D[{t, t^2, 2 t}, {t, 0, 1}, \
         PlotRange -> {{0, 2}, All, {0, 3}}], {PlotRange, PlotRangePadding}]"
      )
      .unwrap(),
      "{PlotRange -> {{0, 2}, All, {0, 3}}, PlotRangePadding -> \
       {{0, 0}, {Scaled[0.05], Scaled[0.05]}, {0, 0}}}"
    );
  }

  #[test]
  fn a_show_led_by_it_frames_the_padded_box() {
    let show = |pp_range: &str| {
      svg(&format!(
        "Show[ParametricPlot3D[{{s, t, s t}}, {{s, 0, 1}}, {{t, 0, 1}}, \
         Mesh -> None, PlotRange -> {pp_range}], \
         PlotRange -> {{{{-1, 2}}, {{-1, 2}}, {{-1, 2}}}}, ViewAngle -> 0.7, \
         Boxed -> False, Axes -> None, ImageSize -> 400]"
      ))
    };
    // The padded box is 1.1 times as wide, so the scene is drawn smaller
    // than with the unpadded explicit range, and like the unnamed range.
    assert_eq!(show("All"), show("Automatic"));
    assert_ne!(
      show("All"),
      show("{{0, 1}, {0, 1}, {0, 1}}"),
      "PlotRange -> All must pad like an automatic range"
    );
  }
}

mod products {
  use super::*;

  /// Equal factors of a product collect into a power whatever they are,
  /// a rendered 3D picture included. Regression: `g g` stayed
  /// `Times[g, g]` for a `Graphics3D` while a `Graphics` gave `g^2`.
  #[test]
  fn equal_pictures_collect_into_a_power() {
    for g in [
      "Graphics3D[{Sphere[]}]",
      "Graphics3D[{Cuboid[]}, Boxed -> False]",
      "Graphics[{Disk[]}]",
    ] {
      clear_state();
      assert_eq!(
        interpret(&format!(
          "g = {g}; {{Head[g g], (g g)[[2]], (g g g)[[2]], \
           (g^2 g)[[2]], g/g, Head[g g^-2], (g g^-3)[[2]]}}"
        ))
        .unwrap(),
        "{Power, 2, 3, 3, 1, Power, -2}",
        "{g}"
      );
    }
  }

  #[test]
  fn equal_pictures_collect_beside_other_factors() {
    clear_state();
    assert_eq!(
      interpret(
        "g = Graphics3D[{Sphere[]}]; h = Graphics3D[{Cuboid[]}]; \
         {Length[g h g], Length[x g g], Head[g h], Length[2 g g]}"
      )
      .unwrap(),
      "{2, 2, Times, 2}"
    );
    assert_eq!(
      interpret("g = Graphics3D[{Sphere[]}]; g g").unwrap(),
      "(-Graphics3D-)^2"
    );
  }

  /// A rendered picture has the boxes of the call it was drawn from.
  #[test]
  fn a_rendered_picture_keeps_its_boxes() {
    clear_state();
    assert_eq!(
      interpret("g = Graphics3D[{Sphere[]}, ImageSize -> 50]; ToBoxes[g]")
        .unwrap(),
      "Graphics3DBox[{SphereBox[{0, 0, 0}]}, ImageSize -> 50]"
    );
    assert_eq!(
      interpret(
        "g = Graphics3D[{Sphere[]}]; ToBoxes[g] === ToBoxes[Graphics3D[{Sphere[]}]]"
      )
      .unwrap(),
      "True"
    );
  }
}

/// Round solids under the perspective camera of a `ViewVector`, the
/// `ViewAngle -> All` field of view, `FaceForm[front, None]` and a 2D
/// `Graphics` set into a scene with `Inset`.
mod perspective_scenes {
  use super::*;

  /// The width and height of everything the `<polygon>`s of an SVG cover.
  fn polygon_extent(svg: &str) -> (f64, f64) {
    let (mut x0, mut x1, mut y0, mut y1) =
      (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for tag in svg.split("<polygon points=\"").skip(1) {
      for pair in tag.split('"').next().unwrap().split_whitespace() {
        let (x, y) = pair.split_once(',').unwrap();
        let (x, y): (f64, f64) = (x.parse().unwrap(), y.parse().unwrap());
        x0 = x0.min(x);
        x1 = x1.max(x);
        y0 = y0.min(y);
        y1 = y1.max(y);
      }
    }
    (x1 - x0, y1 - y0)
  }

  /// A flat cylinder whose axis runs toward the camera is a disk seen
  /// face on. Regression: only the two ends of its axis were moved into
  /// the camera's space, which turned the axis sideways for a disk off the
  /// view axis and drew it as a slanted ellipse.
  #[test]
  fn disk_facing_the_camera_stays_round() {
    for x in ["0", "1.5", "-2"] {
      let (w, h) = polygon_extent(&svg(&format!(
        "Graphics3D[Cylinder[{{{{{x}, 0, 0}}, {{{x}, -0.1, 0}}}}, 0.5], \
         ViewVector -> {{{{0, -15, 0}}, {{0, 0, 0}}}}, Boxed -> False, \
         ImageSize -> {{400, 400}}]"
      )));
      assert!((w / h - 1.0).abs() < 0.03, "x = {x}: {w} x {h}");
    }
  }

  /// The ends of an upright cylinder or cone seen from above open into
  /// ellipses, which make its picture taller than its flat side view.
  #[test]
  fn round_solid_seen_from_above_shows_its_end_disks() {
    for solid in ["Cylinder", "Cone"] {
      let (w, h) = polygon_extent(&svg(&format!(
        "Graphics3D[{solid}[{{{{0, 0, 0}}, {{0, 0, 1}}}}, 1], \
         ViewVector -> {{{{0, -10, 3}}, {{0, 0, 0.5}}}}, Boxed -> False, \
         ImageSize -> {{400, 400}}]"
      )));
      // Side on, the solid is half as tall as it is wide.
      assert!(h / w > 0.6, "{solid}: {w} x {h}");
      assert!(h / w < 0.8, "{solid}: {w} x {h}");
    }
  }

  /// The rims of a cylinder under a `ViewVector` are outlined with the
  /// `EdgeForm` color and opacity.
  #[test]
  fn warped_cylinder_rims_keep_the_edge_form() {
    let scene = |edge: &str| {
      svg(&format!(
        "Graphics3D[{{{edge}, Cylinder[]}}, \
         ViewVector -> {{{{0, -10, 3}}, {{0, 0, 0}}}}, Boxed -> False]"
      ))
    };
    let outlined = scene("EdgeForm[{Red, Opacity[0.5]}]");
    assert!(
      outlined.contains("stroke=\"rgb(255,0,0)\"")
        && outlined.contains("opacity=\"0.5\""),
      "the rims must be stroked in the EdgeForm color and opacity"
    );
    assert!(!scene("EdgeForm[None]").contains("<line "));
  }

  /// A cylinder or cone stretched unevenly by `Scale` keeps the outlined
  /// end circles of the analytic primitive: its rims are stroked in the
  /// `EdgeForm` color, about as many segments as the unscaled solid draws,
  /// while its side (and a cone's apex) stays free of facet lines.
  #[test]
  fn anisotropically_scaled_round_solids_keep_their_rims() {
    let red_strokes = |solid: &str| {
      svg(&format!(
        "Graphics3D[{{EdgeForm[Red], {solid}}}, Boxed -> False]"
      ))
      .matches("stroke=\"rgb(255,0,0)\"")
      .count()
    };
    for solid in ["Cylinder[]", "Cone[]"] {
      let plain = red_strokes(solid);
      let scaled = red_strokes(&format!("Scale[{solid}, {{2, 1, 1}}]"));
      assert!(plain > 0, "{solid}");
      assert!(
        scaled.abs_diff(plain) <= plain / 4,
        "{solid}: {scaled} rim segments vs {plain} unscaled"
      );
    }
    // A sphere has no rim to outline, scaled or not.
    assert_eq!(red_strokes("Scale[Sphere[], {2, 1, 1}]"), 0);
  }

  /// `ViewAngle -> All` opens the camera just far enough to hold the
  /// sphere around the box: for a cube of side 2 seen from 20 away, the
  /// half angle is `ArcSin[Sqrt[3]/20]`, and the cube's near face (19
  /// away) spans `400 (1/19) / Tan[%]` of the 400 pixels.
  #[test]
  fn view_angle_all_holds_the_whole_scene() {
    let scene = |angle: &str| {
      polygon_extent(&svg(&format!(
        "Graphics3D[Cuboid[{{-1, -1, -1}}, {{1, 1, 1}}], \
         ViewVector -> {{{{0, -20, 0}}, {{0, 0, 0}}}}, {angle}\
         ImageSize -> {{400, 400}}, Boxed -> False]"
      )))
    };
    let (w, h) = scene("ViewAngle -> All, ");
    let half_angle = (3.0_f64.sqrt() / 20.0).asin();
    let expected = 400.0 / 19.0 / half_angle.tan();
    assert!((w - expected).abs() < 2.0, "{w} vs {expected}");
    assert!((h - expected).abs() < 2.0, "{h} vs {expected}");
    // The default field of view is much wider.
    assert!(scene("").0 < w / 2.0);
    // A camera aimed beside the box widens the view to keep it whole.
    let (off_axis, _) = polygon_extent(&svg(
      "Graphics3D[Cuboid[{-1, -1, -1}, {1, 1, 1}], \
       ViewVector -> {{0, -20, 0}, {3, 0, 0}}, ViewAngle -> All, \
       ImageSize -> {400, 400}, Boxed -> False]",
    ));
    assert!(off_axis < 0.75 * w, "{off_axis} vs {w}");
  }

  /// `FaceForm[front, None]` draws no back faces: a see-through solid
  /// shows its near wall only, and an open polygon only the side its
  /// corners run counterclockwise on.
  #[test]
  fn face_form_none_hides_back_faces() {
    let solid = |form: &str| {
      polygon_count(&svg(&format!(
        "Graphics3D[{{Opacity[0.5], {form}, Cylinder[]}}, Boxed -> False]"
      )))
    };
    let (both, front) = (solid("FaceForm[Red]"), solid("FaceForm[Red, None]"));
    assert!(front > 0 && front * 2 <= both + 48, "{front} of {both}");
    for corners in [
      "{{0, 0, 0}, {1, 0, 0}, {1, 0, 1}, {0, 0, 1}}",
      "{{0, 0, 0}, {1, 0, 0}, {0, 0, 1}}",
    ] {
      let seen_from = |view: &str| {
        polygon_count(&svg(&format!(
          "Graphics3D[{{FaceForm[Red, None], Polygon[{corners}]}}, \
           ViewPoint -> {view}]"
        )))
      };
      assert!(seen_from("{0, -3, 0}") > 0, "{corners}: front");
      assert_eq!(seen_from("{0, 3, 0}"), 0, "{corners}: back");
    }
  }

  /// `Inset[Graphics[…], {x, y, z}]` sets the 2D picture into the scene at
  /// its own size. Regression: it was read as a text label and dropped.
  #[test]
  fn inset_graphics_is_drawn_at_its_own_size() {
    let scene = svg(
      "Graphics3D[{Sphere[], \
       Inset[Graphics[Disk[], ImageSize -> 60], {0, 0, 2}]}]",
    );
    assert_eq!(scene.matches("<svg").count(), 2);
    let inner = scene.split("<svg").nth(2).unwrap();
    assert!(inner.contains("width=\"60\""), "{}", &inner[..200]);
    // A text inset stays a label.
    let label = svg("Graphics3D[{Sphere[], Inset[\"top\", {0, 0, 2}]}]");
    assert_eq!(label.matches("<svg").count(), 1);
    assert!(label.contains(">top<"));
  }

  // An automatically sized 3D picture too tall for its Pane is redrawn
  // smaller with the framing it had at its own size: a long unboxed slab
  // seen from an explicit ViewPoint still spans the redrawn picture,
  // rather than shrinking to fit its bounding sphere into the narrow box.
  #[test]
  fn pane_shrinks_a_3d_picture_without_reframing_it() {
    let out = svg(
      "Pane[Graphics3D[Cuboid[{0, 0, 0}, {1, 3, 0.2}], Boxed -> False, \
       ViewPoint -> Above], {450, 350}]",
    );
    let ys: Vec<f64> = out
      .split("points=\"")
      .skip(1)
      .flat_map(|rest| {
        rest[..rest.find('"').unwrap()]
          .split_whitespace()
          .filter_map(|pt| pt.split(',').nth(1)?.parse().ok())
          .collect::<Vec<f64>>()
      })
      .collect();
    let span = ys.iter().copied().fold(f64::MIN, f64::max)
      - ys.iter().copied().fold(f64::MAX, f64::min);
    assert!(span > 300.0, "slab spans only {span} of 350 px: {out}");
  }
}

mod translucent_layers {
  use super::*;

  /// The `<g opacity="…">` layers an SVG opens.
  fn layers(svg: &str) -> usize {
    svg.matches("<g opacity=\"").count()
  }

  /// Whether some `<polygon>` carries its own `opacity`.
  fn has_translucent_polygon(svg: &str) -> bool {
    svg
      .split("<polygon ")
      .skip(1)
      .filter_map(|p| p.split("/>").next())
      .any(|p| p.contains(" opacity=\""))
  }

  /// The facets of a translucent smooth solid are painted opaque inside a
  /// translucent layer, its back half in one and its front half in the
  /// next. Regression: each facet carried its own `opacity`, so the
  /// background showed through every anti-aliased cut between two facets
  /// and traced the tessellation across the solid as light seams.
  #[test]
  fn translucent_solid_is_painted_in_seamless_layers() {
    for solid in ["Sphere[]", "Ellipsoid[{0, 0, 0}, {4, 3, 2}]"] {
      let s = svg(&format!(
        "Graphics3D[{{Red, Opacity[0.5], {solid}}}, Boxed -> False]"
      ));
      assert!(polygon_count(&s) > 100, "{solid}");
      assert!(!has_translucent_polygon(&s), "{solid}");
      assert!(s.contains("<g opacity=\"0.5\">"), "{solid}");
      assert!((1..=3).contains(&layers(&s)), "{solid}: {}", layers(&s));
    }
  }

  /// Solids side by side that cover no part of each other share their
  /// layers, and an opaque solid next to them goes underneath without
  /// splitting them up.
  #[test]
  fn solids_side_by_side_share_layers() {
    let s = svg(
      "Graphics3D[{Red, Opacity[0.5], Ellipsoid[{0, 0, 0}, {4, 3, 2}], \
       Ellipsoid[{10, 0, 0}, {4, 3, 2}], Opacity[1], \
       Ellipsoid[{0, 10, 0}, {4, 3, 2}]}, Boxed -> False]",
    );
    assert!(!has_translucent_polygon(&s));
    assert!((1..=3).contains(&layers(&s)), "{}", layers(&s));
  }

  /// Solids of different opacities whose facets interleave in depth keep
  /// a layer per opacity. Regression: each change of opacity closed every
  /// open layer, so two solids side by side were split into a layer per
  /// facet and showed the tessellation as seams.
  #[test]
  fn solids_of_different_opacities_keep_their_layers() {
    let pair = |second: &str| {
      let s = svg(&format!(
        "Graphics3D[{{Opacity[0.7], Ellipsoid[{{0, 0, 0}}, {{1, 6, 1}}], \
         Opacity[{second}], Ellipsoid[{{3, 0, 0}}, {{1, 6, 1}}]}}, \
         Boxed -> False]"
      ));
      assert!(!has_translucent_polygon(&s));
      layers(&s)
    };
    let (same, different) = (pair("0.7"), pair("0.3"));
    assert!((1..=3).contains(&same), "{same}");
    assert!(different <= 2 * same, "{different} vs {same}");
  }

  /// Mesh lines drawn on a translucent surface wait over its open layers
  /// instead of closing them. Regression: every mesh line piece closed the
  /// layers, so the facets were painted in hundreds of layers whose cuts
  /// traced the tessellation across the surface.
  #[test]
  fn mesh_lines_on_a_translucent_surface_keep_its_layers() {
    let surface = |mesh: &str| {
      let s = svg(&format!(
        "Show[ParametricPlot3D[{{2 Cos[t] Sin[p], 2 Sin[t] Sin[p], \
         2 Cos[p]}}, {{t, Pi/3, 2 Pi/3}}, {{p, Pi/3, 2 Pi/3}}, \
         Mesh -> {mesh}, PlotStyle -> Opacity[0.7]]]"
      ));
      assert!(!has_translucent_polygon(&s));
      (layers(&s), s.matches("<line ").count())
    };
    let (plain, _) = surface("None");
    let (meshed, mesh_lines) = surface("{3, 3}");
    assert!(mesh_lines > 10, "{mesh_lines}");
    assert!(meshed <= plain + 4, "{meshed} vs {plain}");
  }

  /// Translucent pieces that cover each other still stack: overlapping
  /// solids are split over more layers, each painted over the ones behind.
  #[test]
  fn overlapping_translucent_solids_stack() {
    let apart = svg(
      "Graphics3D[{Opacity[0.5], Sphere[{0, 0, 0}], Sphere[{5, 0, 0}]}, \
       Boxed -> False]",
    );
    let overlapping = svg(
      "Graphics3D[{Opacity[0.5], Sphere[{0, 0, 0}], Sphere[{0.8, 0, 0}]}, \
       Boxed -> False]",
    );
    assert!(
      layers(&overlapping) > layers(&apart),
      "{} vs {}",
      layers(&overlapping),
      layers(&apart)
    );
  }

  /// An opaque solid inside a translucent one is painted after the
  /// translucent solid's back half and before its front half.
  #[test]
  fn opaque_solid_inside_keeps_its_depth_order() {
    let s = svg(
      "Graphics3D[{Opacity[0.5], Sphere[{0, 0, 0}, 1], Opacity[1], Blue, \
       Sphere[{0, 0, 0}, 0.3]}, Boxed -> False]",
    );
    // The lines of the picture, each marked whether it lies in a layer.
    let mut in_layer = false;
    let mut lines = Vec::new();
    for line in s.lines() {
      if line.starts_with("<g opacity=") {
        in_layer = true;
      } else if line == "</g>" {
        in_layer = false;
      } else if line.starts_with("<polygon") {
        lines.push(in_layer);
      }
    }
    let first_opaque = lines.iter().position(|l| !l).expect("opaque facets");
    let last_opaque = lines.iter().rposition(|l| !l).unwrap();
    assert!(lines[..first_opaque].iter().any(|&l| l), "no layer behind");
    assert!(lines[last_opaque..].iter().any(|&l| l), "no layer in front");
  }

  /// A translucent surface of a plot is painted in layers too.
  #[test]
  fn translucent_plot_surface_is_painted_in_layers() {
    let s = svg(
      "Plot3D[x y, {x, 0, 1}, {y, 0, 1}, PlotStyle -> Opacity[0.5], \
       Mesh -> None]",
    );
    assert!(!has_translucent_polygon(&s));
    assert!(s.contains("<g opacity=\"0.5\">"));
  }

  /// Box edges that run beside a translucent surface without crossing it
  /// are painted beneath its open layers instead of splitting them.
  #[test]
  fn box_edges_beside_a_translucent_surface_keep_its_layers() {
    let plot = |boxed: &str| {
      layers(&svg(&format!(
        "Plot3D[x y, {{x, 0, 1}}, {{y, 0, 1}}, PlotStyle -> Opacity[0.5], \
         Mesh -> None, Axes -> False, Boxed -> {boxed}]"
      )))
    };
    let (boxed, unboxed) = (plot("True"), plot("False"));
    assert!(boxed <= unboxed + 4, "{boxed} vs {unboxed}");
  }
}

mod plot3d_cuts {
  use super::*;

  fn eval(expr: &str) -> String {
    clear_state();
    interpret(expr).unwrap()
  }

  /// A `RegionFunction` cuts a space curve of `ParametricPlot3D`, ending it
  /// on the region's edge. Regression: the option was ignored for curves.
  #[test]
  fn region_function_cuts_a_parametric_curve() {
    assert_eq!(
      eval(
        "Cases[ParametricPlot3D[{0, t, 0}, {t, 0, 1}, \
         RegionFunction -> Function[{x, y, z}, y <= 1/2]], \
         Line[p_] :> Round[p[[{1, -1}]], 0.001], Infinity]"
      ),
      "{{{0., 0., 0.}, {0., 0.5, 0.}}}"
    );
    // A region the curve only touches at one point leaves nothing.
    assert_eq!(
      eval(
        "Cases[ParametricPlot3D[{0, t, 0}, {t, 0, 1}, \
         RegionFunction -> Function[{x, y, z}, 2 y <= 0]], _Line, Infinity]"
      ),
      "{}"
    );
    // The region also receives the parameter, and the curve re-enters it.
    assert_eq!(
      eval(
        "Length[Cases[ParametricPlot3D[{Cos[t], Sin[t], t}, {t, 0, 2 Pi}, \
         RegionFunction -> Function[{x, y, z, t}, x > 0]], _Line, Infinity]]"
      ),
      "2"
    );
  }

  /// A curve that jumps at the condition of an `If` is broken there
  /// (`Exclusions -> Automatic`), not joined by a riser, unless
  /// `Exclusions -> None` asks for it; a continuous `If` is not broken.
  #[test]
  fn parametric_curve_breaks_at_a_jump() {
    assert_eq!(
      eval(
        "Cases[ParametricPlot3D[{t, If[t > 1/2, 1, 0], 0}, {t, 0, 1}], \
         Line[p_] :> Round[p[[{1, -1}]], 0.001], Infinity]"
      ),
      "{{{0., 0., 0.}, {0.5, 0., 0.}}, {{0.5, 1., 0.}, {1., 1., 0.}}}"
    );
    assert_eq!(
      eval(
        "Length[Cases[ParametricPlot3D[{t, If[t > 1/2, 1, 0], 0}, \
         {t, 0, 1}, Exclusions -> None], _Line, Infinity]]"
      ),
      "1"
    );
    assert_eq!(
      eval(
        "Length[Cases[ParametricPlot3D[{t, If[t > 1/2, t, 1 - t], 0}, \
         {t, 0, 1}], _Line, Infinity]]"
      ),
      "1"
    );
  }

  /// A surface that jumps where the condition of an `If` flips is cut open
  /// there: every facet lies on one of the two levels, none stands as a
  /// wall between them, and no mesh line crosses the jump.
  #[test]
  fn parametric_surface_is_cut_open_at_a_jump() {
    let heights = eval(
      "Union[Round[Flatten[Cases[Normal[ParametricPlot3D[{u, v, \
       If[u > v, 1, 0]}, {u, 0, 1}, {v, 0, 1}]], (Polygon | Line)[p_] :> \
       p[[All, 3]], Infinity]], 0.001]]",
    );
    assert_eq!(heights, "{0., 1.}");
    // A condition met through a `Which` cuts as well.
    let heights = eval(
      "Union[Round[Flatten[Cases[Normal[ParametricPlot3D[{u, v, \
       Which[u + v < 1, 0, True, 1]}, {u, 0, 1}, {v, 0, 1}, Mesh -> None]], \
       Polygon[p_] :> p[[All, 3]], Infinity]], 0.001]]",
    );
    assert_eq!(heights, "{0., 1.}");
    // A continuous piecewise surface stays closed.
    let walls = eval(
      "Length[Select[Round[Flatten[Cases[Normal[ParametricPlot3D[{u, v, \
       If[u > v, u, v]}, {u, 0, 1}, {v, 0, 1}, Mesh -> None]], \
       Polygon[p_] :> p[[All, 3]], Infinity]], 0.001], 0 < # < 1 &]] > 0",
    );
    assert_eq!(walls, "True");
  }

  /// A line of no length (a curve standing still) inside an explicit
  /// `PlotRange` is still drawn, as a dot. Regression: clipping it to the
  /// range dropped it, having no direction to clip along.
  #[test]
  fn zero_length_line_inside_explicit_range_is_drawn() {
    let out = svg(
      "Graphics3D[{Red, Thickness[0.04], Line[{{0.2, 0.6, 0.8}, \
       {0.2, 0.6, 0.8}}]}, PlotRange -> {{0, 1}, {0, 1}, {0, 1}}]",
    );
    assert!(out.contains("stroke=\"rgb(255,0,0)\""), "{out}");
    let out = svg(
      "ParametricPlot3D[{1/5, 3/5, 4/5}, {u, 0, 1}, \
       PlotRange -> {{0, 1}, {0, 1}, {0, 1}}, PlotStyle -> {Red, Thick}]",
    );
    assert!(out.contains("stroke=\"rgb(255,0,0)\""), "{out}");
  }

  /// `RegionPlot3D`'s `BoundaryStyle` outlines the region where its
  /// surface meets the faces of the plot box, also when it is drawn
  /// through `Show`, and in the style given as a list of directives.
  /// Regression: the outline was looked for on the faces of the padded
  /// sampling box and none was found, and a style list scoped itself away
  /// from the outline in the extracted complex.
  #[test]
  fn region_plot3d_boundary_style_outlines_the_region() {
    let plot = "RegionPlot3D[x + z <= 1, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}, \
                PlotStyle -> Transparent, Mesh -> None, \
                BoundaryStyle -> {Red, Thick}]";
    assert!(svg(plot).contains("stroke=\"rgb(255,0,0)\""));
    let shown = svg(&format!("Show[Graphics3D[Point[{{0, 0, 0}}]], {plot}]"));
    assert!(shown.contains("stroke=\"rgb(255,0,0)\" stroke-width=\"2.0\""));
  }

  /// Each curve of a `ParametricPlot3D` keeps its `PlotStyle` entry to
  /// itself. Regression: the curves' directives were spliced into one flat
  /// primitive list, so a translucent `RGBColor[r, g, b, a]` (and a
  /// `Thick`) of one curve leaked into every curve drawn after it.
  #[test]
  fn parametric_plot3d_curve_styles_do_not_leak() {
    let out = svg(
      "ParametricPlot3D[{{t, 0, t/2}, {t, t, 0}, {0, t, t}}, {t, 0, 1}, \
        PlotStyle -> {{RGBColor[1, 0, 1, 0.5]}, {Red, Thick}, {Blue}}]",
    );
    let polyline = |color: &str| {
      out
        .split("<polyline")
        .skip(1)
        .map(|p| p.split('>').next().unwrap_or(""))
        .find(|p| p.contains(&format!("stroke=\"rgb({color})\"")))
        .unwrap_or_else(|| panic!("no {color} curve in {out}"))
        .to_string()
    };
    assert!(polyline("255,0,255").contains("opacity=\"0.5\""));
    assert!(!polyline("255,0,0").contains("opacity"));
    assert!(!polyline("0,0,255").contains("opacity"));
  }

  /// `FaceGrids` lines (and box edges) on the faces turned away from the
  /// viewer lie behind everything in the box, so a curve running along one
  /// of them is drawn over its whole length. Regression: the gray grid
  /// pieces were depth-sorted piece by piece among the curve's pieces, and
  /// those whose midpoints sorted nearer cut through the curve.
  #[test]
  fn back_face_grid_lines_stay_behind_a_curve_on_them() {
    for boxed in ["False", "True"] {
      let out = svg(&format!(
        "ParametricPlot3D[{{0, t, 0}}, {{t, 0, 1}}, PlotStyle -> {{Red, Thick}}, \
          PlotRange -> {{0, 1}}, Axes -> False, Boxed -> {boxed}, \
          BoxStyle -> Blue, \
          FaceGrids -> {{{{{{0, 0, -1}}, {{{{0, 1}}, {{0, 1}}}}}}}}]"
      ));
      let first_red = out.find("stroke=\"rgb(255,0,0)\"").expect("red curve");
      let last_grid = out
        .rfind("stroke=\"rgb(217,217,217)\"")
        .expect("face grid lines");
      assert!(
        last_grid < first_red,
        "Boxed -> {boxed}: grid drawn over curve"
      );
      if boxed == "True" {
        // The back edge under the curve (x = 0 on the floor) is drawn
        // before it; front edges still come after.
        let blue: Vec<usize> = out
          .match_indices("stroke=\"rgb(0,0,255)\"")
          .map(|(i, _)| i)
          .collect();
        assert!(blue.iter().any(|&i| i < first_red));
        assert!(blue.iter().any(|&i| i > first_red));
      }
    }
  }
}

/// The face and box a 3D `Text` label is set in.
mod text3d_face_and_frame {
  use super::*;

  fn export(code: &str) -> String {
    clear_state();
    interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
  }

  /// `Style[…, FontFamily -> f]` sets a 3D label in that face, as it does
  /// a 2D one, rather than in the default sans-serif face.
  #[test]
  fn style_font_family_sets_the_label_face() {
    let svg = export(
      r#"Graphics3D[{Text[Style["x", Italic, FontFamily -> "Times", 12], {1, 0, 0}], Text["y", {0, 1, 0}]}, Boxed -> False]"#,
    );
    let x = svg.find(">x</text>").expect("x label");
    let x_tag = &svg[svg[..x].rfind("<text").unwrap()..x];
    assert!(x_tag.contains("font-family=\"Times"), "{x_tag}");
    assert!(x_tag.contains("font-style=\"italic\""), "{x_tag}");
    let y = svg.find(">y</text>").expect("y label");
    let y_tag = &svg[svg[..y].rfind("<text").unwrap()..y];
    assert!(!y_tag.contains("Times"), "{y_tag}");
  }

  /// A `FontFamily -> f` directive in the primitive list (or a `Style`
  /// around the primitives) reaches the labels that follow it.
  #[test]
  fn font_family_directive_reaches_following_labels() {
    for code in [
      r#"Graphics3D[{FontFamily -> "Courier", Text["p", {0, 0, 0}]}]"#,
      r#"Graphics3D[{Style[Text["p", {0, 0, 0}], FontFamily -> "Courier"]}]"#,
    ] {
      let svg = export(code);
      let p = svg.find(">p</text>").expect("p label");
      let tag = &svg[svg[..p].rfind("<text").unwrap()..p];
      assert!(tag.contains("font-family=\"Courier"), "{code}: {tag}");
    }
  }

  /// `Text[Grid[…, Frame -> True], pos, Background -> c]` draws the grid
  /// with its rules, on a panel of the background color that fills the
  /// grid's box, instead of flattening it to a line of text.
  #[test]
  fn framed_grid_label_is_drawn_with_its_frame_and_background() {
    let svg = export(
      r#"Graphics3D[{Text[Grid[{{Style["abc", 12]}}, Frame -> True], {0, 0, 0}, Background -> LightYellow]}, Boxed -> False]"#,
    );
    let at = svg.find("<svg x=").expect("grid picture");
    let picture = &svg[at..at + svg[at..].find("</svg>").unwrap()];
    assert!(picture.contains(">abc</text>"), "{picture}");
    assert_eq!(picture.matches("<line ").count(), 4, "{picture}");
    let panel = &svg[svg[..at].rfind("<rect").unwrap()..at];
    assert!(panel.contains("fill=\"rgb(255,255,217)\""), "{panel}");
    let attr = |s: &str, name: &str| -> f64 {
      s.split(&format!(" {name}=\""))
        .nth(1)
        .and_then(|v| v.split('"').next())
        .and_then(|v| v.parse().ok())
        .unwrap()
    };
    // The panel sits exactly where the picture does.
    assert_eq!(attr(panel, "x"), attr(picture, "x"));
    assert_eq!(attr(panel, "y"), attr(picture, "y"));
  }

  /// The text of a `Row` label holding a matrix is set in the proportional
  /// text face, as the 2D `Text` sets it, not the monospace face of
  /// typeset output; a `FontFamily` directive still picks its face.
  #[test]
  fn row_with_matrix_label_uses_the_text_face() {
    let tag_of = |svg: &str, text: &str| -> String {
      let at = svg.find(&format!(">{text}</text>")).expect("label text");
      svg[svg[..at].rfind("<text").unwrap()..at].to_string()
    };
    for (head, pos) in [("Graphics3D", "{0, 0, 1}"), ("Graphics", "{0, 0}")] {
      let svg = export(&format!(
        r#"{head}[{{Text[Style[Row[{{"ab=", MatrixForm[{{1, 0}}]}}], 14, Bold], {pos}]}}]"#
      ));
      let tag = tag_of(&svg, "ab=");
      assert!(tag.contains("sans-serif"), "{head}: {tag}");
      assert!(!tag.contains("monospace"), "{head}: {tag}");
    }
    let svg = export(
      r#"Graphics3D[{FontFamily -> "Courier", Text[Row[{"ab=", MatrixForm[{1, 0}]}], {0, 0, 1}]}]"#,
    );
    let tag = tag_of(&svg, "ab=");
    assert!(tag.contains("Courier"), "{tag}");
  }

  /// A `Grid` without a frame is still set as lines of text.
  #[test]
  fn unframed_grid_label_stays_text() {
    let svg = export(
      r#"Graphics3D[{Text[Grid[{{"abc"}}], {0, 0, 0}]}, Boxed -> False]"#,
    );
    assert!(!svg.contains("<svg x="), "{svg}");
    assert!(svg.contains("abc"), "{svg}");
  }

  fn text3d_element(style: &str) -> Option<String> {
    clear_state();
    let svg = interpret(&format!(
      "ExportString[Graphics3D[{{Sphere[], Text[Style[\"label\", 10, \
       {style}], {{0, 0, 0}}]}}], \"SVG\"]"
    ))
    .unwrap();
    let end = svg.find(">label</text>")?;
    let start = svg[..end].rfind("<text")?;
    Some(svg[start..end].to_string())
  }

  /// `Style[s, Transparent]` hides a `Graphics3D` label, as it does a 2D
  /// `Text`, instead of drawing it in the default black.
  #[test]
  fn text3d_transparent_style_hides_the_label() {
    assert_eq!(text3d_element("Transparent"), None);
    assert_eq!(text3d_element("Opacity[0]"), None);
  }

  /// An `Opacity` among a label's `Style` directives, or the alpha of its
  /// color, fades the `Graphics3D` label.
  #[test]
  fn text3d_style_opacity_fades_the_label() {
    let faded = text3d_element("Opacity[0.3]").unwrap();
    assert!(faded.contains("opacity=\"0.3\""), "{faded}");
    let faded = text3d_element("Red, Opacity[0.5]").unwrap();
    assert!(faded.contains("fill=\"rgb(255,0,0)\""), "{faded}");
    assert!(faded.contains("opacity=\"0.5\""), "{faded}");
    let faded = text3d_element("RGBColor[0, 0, 1, 0.25]").unwrap();
    assert!(faded.contains("fill=\"rgb(0,0,255)\""), "{faded}");
    assert!(faded.contains("opacity=\"0.25\""), "{faded}");
    let opaque = text3d_element("Red").unwrap();
    assert!(!opaque.contains("opacity="), "{opaque}");
  }
}

/// An explicit camera given by `ViewMatrix -> {t, p}`: the transformation
/// `t` and then the projection `p` carry the scene to the screen, and the
/// picture is fitted to where the corners of its box land.
mod view_matrix {
  use super::*;

  /// The `(x, y)` points of each `<polygon>` of an SVG.
  fn polygons(svg: &str) -> Vec<Vec<(f64, f64)>> {
    svg
      .split("<polygon points=\"")
      .skip(1)
      .map(|tag| {
        tag
          .split('"')
          .next()
          .unwrap()
          .split_whitespace()
          .map(|pair| {
            let (x, y) = pair.split_once(',').unwrap();
            (x.parse().unwrap(), y.parse().unwrap())
          })
          .collect()
      })
      .collect()
  }

  /// The width and height of what a list of points covers.
  fn extent(points: &[(f64, f64)]) -> (f64, f64) {
    let xs = points.iter().map(|p| p.0);
    let ys = points.iter().map(|p| p.1);
    (
      xs.clone().fold(f64::MIN, f64::max) - xs.fold(f64::MAX, f64::min),
      ys.clone().fold(f64::MIN, f64::max) - ys.fold(f64::MAX, f64::min),
    )
  }

  const FLAT: &str = "Polygon[{{0, 0, 0}, {1, 0, 0}, {1, 2, 0}}]";
  /// A perspective projection looking down -z, with its near plane at
  /// distance 1 and its far plane at 16 (what `glFrustum` builds).
  const FRUSTUM: &str =
    "{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, -17/15, -32/15}, {0, 0, -1, 0}}";

  /// With identity matrices the x and y coordinates are the screen ones:
  /// the triangle is seen straight on, twice as tall as it is wide, with
  /// its right angle at the bottom right.
  #[test]
  fn identity_matrices_show_x_and_y_on_screen() {
    let svg = svg(&format!(
      "Graphics3D[{FLAT}, ViewMatrix -> {{IdentityMatrix[4], \
       IdentityMatrix[4]}}, Boxed -> False]"
    ));
    let polys = polygons(&svg);
    assert_eq!(polys.len(), 1, "{svg}");
    let (w, h) = extent(&polys[0]);
    assert!((h / w - 2.0).abs() < 0.02, "{w} x {h}: {svg}");
    // SVG's y runs down, so the bottom right corner has the largest x and y.
    let (x_max, y_max) = polys[0]
      .iter()
      .fold((f64::MIN, f64::MIN), |(a, b), (x, y)| {
        (a.max(*x), b.max(*y))
      });
    assert!(polys[0].contains(&(x_max, y_max)), "{svg}");
  }

  /// The transformation is applied before the projection: a quarter turn
  /// about z lays the tall triangle on its side.
  #[test]
  fn transformation_turns_the_scene() {
    let svg = svg(&format!(
      "Graphics3D[{FLAT}, ViewMatrix -> {{TransformationMatrix[\
       RotationTransform[Pi/2, {{0, 0, 1}}]], IdentityMatrix[4]}}, \
       Boxed -> False]"
    ));
    let polys = polygons(&svg);
    assert_eq!(polys.len(), 1, "{svg}");
    let (w, h) = extent(&polys[0]);
    assert!((w / h - 2.0).abs() < 0.02, "{w} x {h}: {svg}");
  }

  /// An explicit `ViewMatrix` overrides the other view options.
  #[test]
  fn other_view_options_are_ignored() {
    let plain = svg(&format!(
      "Graphics3D[{FLAT}, ViewMatrix -> {{IdentityMatrix[4], \
       IdentityMatrix[4]}}, Boxed -> False]"
    ));
    let with_options = svg(&format!(
      "Graphics3D[{FLAT}, ViewMatrix -> {{IdentityMatrix[4], \
       IdentityMatrix[4]}}, Boxed -> False, ViewPoint -> {{3, 1, 2}}, \
       ViewCenter -> {{2.5, 5, 1.5}}, ViewVertical -> {{1, 0, 0}}, \
       ViewAngle -> 10 Degree]"
    ));
    assert_eq!(polygons(&plain), polygons(&with_options));
  }

  /// Under a perspective projection a square twice as far away is drawn
  /// half as large, and the nearer one is drawn over it.
  #[test]
  fn perspective_projection_shrinks_distant_faces() {
    let svg = svg(&format!(
      "Graphics3D[{{Polygon[{{{{-1, -1, -2}}, {{1, -1, -2}}, {{1, 1, -2}}, \
       {{-1, 1, -2}}}}], Polygon[{{{{-1, -1, -4}}, {{1, -1, -4}}, \
       {{1, 1, -4}}, {{-1, 1, -4}}}}]}}, ViewMatrix -> {{IdentityMatrix[4], \
       {FRUSTUM}}}, Boxed -> False]"
    ));
    let sizes: Vec<f64> = polygons(&svg).iter().map(|p| extent(p).0).collect();
    let (small, large) = (
      sizes.iter().copied().fold(f64::MAX, f64::min),
      sizes.iter().copied().fold(f64::MIN, f64::max),
    );
    assert!((large / small - 2.0).abs() < 0.02, "{sizes:?}: {svg}");
    // The far square is painted first.
    let first = extent(&polygons(&svg)[0]).0;
    assert!((first - small).abs() < 1.0, "{sizes:?}: {svg}");
  }

  /// A face reaching behind the camera keeps the part in front of its near
  /// plane rather than vanishing.
  #[test]
  fn face_through_the_camera_is_cut_at_the_near_plane() {
    let svg = svg(&format!(
      "Graphics3D[{{Polygon[{{{{-1, -1, -5}}, {{1, -1, -5}}, {{1, -1, 3}}, \
       {{-1, -1, 3}}}}], Polygon[{{{{-1, 1, -3}}, {{1, 1, -3}}, \
       {{1, 2, -3}}}}]}}, ViewMatrix -> {{IdentityMatrix[4], {FRUSTUM}}}, \
       Boxed -> False]"
    ));
    let polys = polygons(&svg);
    assert!(polys.len() >= 2, "{svg}");
    for poly in &polys {
      for (x, y) in poly {
        assert!(x.is_finite() && y.is_finite(), "{svg}");
      }
    }
  }

  /// The box is drawn through the matrices too: its edges stay straight
  /// lines between the projected corners, so the picture keeps them in.
  #[test]
  fn box_is_drawn_through_the_matrices() {
    let svg = svg(&format!(
      "Graphics3D[{{Polygon[{{{{-1, -1, -2}}, {{1, -1, -2}}, {{1, 1, -2}}, \
       {{-1, 1, -2}}}}], Polygon[{{{{-1, -1, -4}}, {{1, -1, -4}}, \
       {{1, 1, -4}}, {{-1, 1, -4}}}}]}}, ViewMatrix -> {{IdentityMatrix[4], \
       {FRUSTUM}}}]"
    ));
    assert!(svg.contains("<line"), "{svg}");
    let width: f64 = svg
      .split("width=\"")
      .nth(1)
      .and_then(|s| s.split('"').next())
      .and_then(|s| s.parse().ok())
      .unwrap();
    for part in svg.split("<line ").skip(1) {
      for key in ["x1=\"", "x2=\""] {
        let x: f64 = part
          .split(key)
          .nth(1)
          .and_then(|s| s.split('"').next())
          .and_then(|s| s.parse().ok())
          .unwrap();
        assert!((-1.0..=width + 1.0).contains(&x), "{svg}");
      }
    }
  }
}

mod list_volume_plots {
  use super::*;

  /// `array[[k, j, i]]` sits at x = i, y = j, z = k: the array becomes the
  /// `Raster3D` as it is, spanning the sample positions `1 … n`.
  #[test]
  fn list_density_plot3d_rasters_the_array() {
    clear_state();
    assert_eq!(
      interpret(
        "g = ListDensityPlot3D[Table[i + 2 j + 3 k, {k, 2}, {j, 3}, {i, 4}]]; \
         {Head[g], Dimensions[g[[1, 1, 1]]], g[[1, 1, 2]], \
         PlotRange /. Options[g]}"
      )
      .unwrap(),
      "{Graphics3D, {2, 3, 4}, {{1., 1., 1.}, {4., 3., 2.}}, \
       {{1., 4.}, {1., 3.}, {1., 2.}}}"
    );
  }

  #[test]
  fn list_density_plot3d_uses_data_range_and_passes_options_on() {
    clear_state();
    assert_eq!(
      interpret(
        "g = ListDensityPlot3D[Table[x y z, {z, 3}, {y, 3}, {x, 3}], \
         DataRange -> {{-1, 1}, {0, 2}, {-2, 2}}, Axes -> False]; \
         {g[[1, 1, 2]], Axes /. Options[g]}"
      )
      .unwrap(),
      "{{{-1., 0., -2.}, {1., 2., 2.}}, False}"
    );
  }

  /// The samples a `RegionFunction` rejects (called with x, y, z and the
  /// value) are left out, as transparent cells.
  #[test]
  fn list_density_plot3d_honors_region_function() {
    clear_state();
    assert_eq!(
      interpret(
        "g = ListDensityPlot3D[Table[x, {z, 2}, {y, 2}, {x, 3}], \
         RegionFunction -> Function[{x, y, z, f}, f < 3]]; \
         Union[Flatten[g[[1, 1, 1]][[All, All, 3]]]]"
      )
      .unwrap(),
      "{0.}"
    );
    assert_eq!(
      interpret(
        "g = DensityPlot3D[x, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, \
         PlotPoints -> 3, RegionFunction -> Function[{x, y, z}, x < 0.5]]; \
         Union[Flatten[g[[1, 1, 1]][[All, All, 3]]]]"
      )
      .unwrap(),
      "{0.}"
    );
  }

  #[test]
  fn list_density_plot3d_leaves_non_arrays_unevaluated() {
    clear_state();
    for data in ["{1, 2, 3}", "{{1, 2}, {3, 4}}", "{{{1, 2}, {3}}}"] {
      let expr = format!("ListDensityPlot3D[{data}]");
      assert_eq!(interpret(&expr).unwrap(), expr);
    }
  }

  /// Without a slice specification the three center planes are drawn; the
  /// array is interpolated linearly between its samples, so a linear
  /// array's values on them span its full range.
  #[test]
  fn list_slice_density_plot3d_defaults_to_center_planes() {
    clear_state();
    let plot = "ListSliceDensityPlot3D[Table[x + y + z, {z, 3}, {y, 3}, \
                {x, 3}], PlotPoints -> 3]";
    assert_eq!(
      interpret(&format!(
        "{{Head[{plot}], SameQ[{plot}, ListSliceDensityPlot3D[Table[x + y \
         + z, {{z, 3}}, {{y, 3}}, {{x, 3}}], \"CenterPlanes\", PlotPoints \
         -> 3]], Length[First[{plot}[[1, 1]]]], PlotRange /. \
         Options[{plot}]}}"
      ))
      .unwrap(),
      "{Graphics3D, True, 19, {{1., 3.}, {1., 3.}, {1., 3.}}}"
    );
  }

  #[test]
  fn list_slice_contour_plot3d_draws_bands_on_the_slices() {
    clear_state();
    assert_eq!(
      interpret(
        "g = ListSliceContourPlot3D[Table[x + y + z, {z, 3}, {y, 3}, \
         {x, 3}], \"ZStackedPlanes\", DataRange -> {{0, 1}, {0, 1}, \
         {0, 1}}, Contours -> 3]; {Head[g], Length[g[[1, 1, 2]]] - 1, \
         PlotRange /. Options[g]}"
      )
      .unwrap(),
      "{Graphics3D, 4, {{0., 1.}, {0., 1.}, {0., 1.}}}"
    );
  }

  /// The slice plots draw only the facets a `RegionFunction` keeps.
  #[test]
  fn slice_plots_honor_region_function() {
    clear_state();
    assert_eq!(
      interpret(
        "count[g_] := Length[Cases[g, Polygon[__], Infinity]]; \
         d = Table[x, {z, 5}, {y, 5}, {x, 5}]; \
         {count[ListSliceDensityPlot3D[d, \"ZStackedPlanes\"]], \
         count[ListSliceDensityPlot3D[d, \"ZStackedPlanes\", \
         RegionFunction -> Function[{x, y, z}, x <= 3]]]}"
      )
      .unwrap(),
      "{48, 24}"
    );
  }
}

mod translucent_surface_seams {
  use super::*;

  /// The translucent layers (`<g opacity="…">` groups) an SVG paints.
  fn layer_count(svg: &str) -> usize {
    svg.matches("<g opacity=").count()
  }

  /// How many facets are widened across a cut into their neighbor (drawn
  /// with more than three corners), which hides the anti-aliasing seam.
  fn widened_count(svg: &str) -> usize {
    svg
      .split("<polygon points=\"")
      .skip(1)
      .filter(|p| p.split('"').next().unwrap().split_whitespace().count() > 3)
      .count()
  }

  const SURFACE: &str = "Plot3D[x y, {x, 0, 1}, {y, 0, 1}, \
    PlotStyle -> Opacity[0.5], Mesh -> None, \
    RegionFunction -> Function[{x, y, z}, x^2 + y^2 < 1]]";

  /// The boundary line of a translucent surface cut by a `RegionFunction`
  /// no longer closes the open translucent layer at every piece, which
  /// split the surface into over a hundred layers with light seams along
  /// every cut between them; its facets are widened across their cuts.
  #[test]
  fn region_boundary_keeps_one_translucent_layer() {
    let s = svg(SURFACE);
    assert!(layer_count(&s) <= 8, "{} layers", layer_count(&s));
    assert!(
      widened_count(&s) * 2 > polygon_count(&s),
      "{} of {} facets widened",
      widened_count(&s),
      polygon_count(&s)
    );
  }

  /// The same holds when the surface is combined with other primitives by
  /// `Show`, which renders it as a general `Graphics3D` scene.
  #[test]
  fn region_boundary_keeps_layers_in_a_shown_scene() {
    let s = svg(&format!(
      "Show[{SURFACE}, Graphics3D[{{Blue, \
       Line[{{{{0.5, 0.5, 0}}, {{0.5, 0.5, 1}}}}]}}]]"
    ));
    assert!(layer_count(&s) <= 8, "{} layers", layer_count(&s));
    assert!(s.contains("stroke=\"rgb(0,0,255)\""), "{s}");
  }

  /// A line behind a translucent surface is still painted before the
  /// surface facets in front of it, so it shows through them dimmed.
  #[test]
  fn line_behind_translucent_surface_stays_beneath_it() {
    let s = svg(
      "Graphics3D[{{Opacity[0.5], Red, Sphere[{0, 0, 0}, 1]}, \
       {Blue, Line[{{0, 0, -0.5}, {0, 0, 0.5}}]}}, ViewPoint -> {3, 1, 0.7}]",
    );
    let line = s.find("stroke=\"rgb(0,0,255)\"").expect("the line");
    let last_layer = s.rfind("<g opacity=").expect("a translucent layer");
    assert!(
      line < last_layer,
      "the line is painted over the front facets"
    );
  }
}

/// A flat face under a light at a point is lit spot by spot, as in Wolfram:
/// the light's direction and distance change across the face.
mod flat_faces_under_positional_lights {
  use super::*;

  /// The least and greatest red level any fill of the picture `s` takes,
  /// counting the end colors of its gradients.
  fn red_levels(s: &str) -> (u8, u8) {
    let stops = s
      .split("stop-color=\"#")
      .skip(1)
      .map(|c| u8::from_str_radix(&c[..2], 16).unwrap());
    let flat = s
      .split("<polygon ")
      .skip(1)
      .filter_map(|p| p.split("fill=\"rgb(").nth(1))
      .map(|c| c.split(',').next().unwrap().parse().unwrap());
    let levels: Vec<u8> = stops.chain(flat).collect();
    (*levels.iter().min().unwrap(), *levels.iter().max().unwrap())
  }

  fn lit_square(light: &str) -> String {
    svg(&format!(
      "Graphics3D[{{EdgeForm[], White, \
       Polygon[{{{{-1, -1, 0}}, {{1, -1, 0}}, {{1, 1, 0}}, {{-1, 1, 0}}}}]}}, \
       Lighting -> {{{light}}}, ViewPoint -> {{0, 0, 10}}, Boxed -> False]"
    ))
  }

  /// A light one unit above the middle of a square meets it head on there
  /// and at the angle with cosine 1/Sqrt[3] in the corners. Regression:
  /// each of the square's two triangles was filled in one color.
  #[test]
  fn point_light_brightens_the_near_middle_of_a_face() {
    let (least, greatest) =
      red_levels(&lit_square("{\"Point\", White, {0, 0, 1}}"));
    assert!((145..=149).contains(&least), "corners: {least}");
    assert!(greatest >= 253, "middle: {greatest}");
  }

  /// The cone of a spot light falls on the middle of the square only.
  #[test]
  fn spot_light_lights_only_its_cone() {
    let (least, greatest) = red_levels(&lit_square(
      "{\"Spot\", White, {{0, 0, 1}, {0, 0, 0}}, Pi/6}",
    ));
    assert_eq!(least, 0);
    assert!(greatest >= 250, "middle: {greatest}");
  }

  /// A light that is the same everywhere still fills a face in one color.
  #[test]
  fn directional_light_fills_a_face_evenly() {
    let s = lit_square("{\"Directional\", White, {{0, 0, 10}, {0, 0, 0}}}");
    let (least, greatest) = red_levels(&s);
    assert_eq!(least, greatest);
    assert!(!s.contains("<linearGradient"), "{s}");
  }

  /// Each face of a translucent box is one translucent layer of opaque
  /// pieces. Regression: its two triangles differed in color and were
  /// painted one by one, so the diagonal showed as a seam.
  #[test]
  fn translucent_faces_show_no_diagonal() {
    let s = svg(
      "Graphics3D[{Opacity[0.9], Cuboid[]}, \
       Lighting -> {{\"Point\", White, {2, -2, 3}}}, Boxed -> False]",
    );
    assert_eq!(s.matches("<g opacity=\"0.9\">").count(), 6, "{s}");
    assert!(
      !s.split("<polygon ").skip(1).any(|p| p
        .split("/>")
        .next()
        .unwrap()
        .contains("opacity=")),
      "a piece is painted translucently on its own: {s}"
    );
  }

  /// `Opacity[0]` leaves the outlines of the faces and paints no fill.
  #[test]
  fn invisible_faces_paint_only_their_outline() {
    let s = svg(
      "Graphics3D[{Opacity[0], Cuboid[]}, \
       Lighting -> {{\"Point\", White, {2, -2, 3}}}, Boxed -> False]",
    );
    assert!(!s.contains("<polygon"), "{s}");
    assert!(s.contains("<line"), "{s}");
  }
}

/// The automatic range of a `ParametricPlot3D` curve drops its outlying
/// stretches axis by axis, as `Plot` does with its y range: a trajectory
/// whose transient shoots far out (an ODE solution settling onto a limit
/// cycle) is framed where it settles and cut off at the box, while
/// `PlotRange -> All` keeps every point and a curve without outliers keeps
/// its whole extent.
mod parametric_curve_automatic_range {
  use super::*;

  fn z_range(options: &str) -> (f64, f64) {
    let out = interpret(&format!(
      "N[Last[PlotRange /. Options[ParametricPlot3D[{{t, Sin[t], \
       1/(t^2 + 1/1000)}}, {{t, -3, 3}}{options}]]]]"
    ))
    .unwrap();
    let nums: Vec<f64> = out
      .trim_matches(|c| c == '{' || c == '}')
      .split(',')
      .map(|v| v.trim().parse().unwrap())
      .collect();
    (nums[0], nums[1])
  }

  #[test]
  fn clips_a_spike_off_the_automatic_range() {
    clear_state();
    let (lo, hi) = z_range("");
    assert!(lo > 0.0 && hi > 1.0 && hi < 50.0, "{lo} {hi}");
    let (lo, hi) = z_range(", PlotRange -> Automatic");
    assert!(lo > 0.0 && hi < 50.0, "{lo} {hi}");
  }

  #[test]
  fn plot_range_all_keeps_the_spike() {
    clear_state();
    assert_eq!(
      interpret(
        "PlotRange /. Options[ParametricPlot3D[{t, Sin[t], \
         1/(t^2 + 1/1000)}, {t, -3, 3}, PlotRange -> All]]"
      )
      .unwrap(),
      "{All, All, All}"
    );
  }

  #[test]
  fn a_curve_without_outliers_keeps_its_extent() {
    clear_state();
    assert_eq!(
      interpret(
        "Round[PlotRange /. Options[ParametricPlot3D[{Cos[t], Sin[t], t}, \
         {t, 0, 6}]], 1/100]"
      )
      .unwrap(),
      "{{-1, 1}, {-1, 1}, {0, 6}}"
    );
  }
}

mod edge_on_faces {
  use super::*;

  /// A face seen exactly edge-on (the line of sight lies in its plane)
  /// collapses onto a line and paints nothing. Regression: without
  /// `EdgeForm`, its seam hairline still drew that line as a dark streak
  /// across the faces behind it.
  #[test]
  fn edge_on_face_without_edges_paints_nothing() {
    let s = svg(
      "Graphics3D[{EdgeForm[None], \
       Polygon[{{0, 0, 0}, {1, 0, 0}, {1, 0, 1}}], \
       Polygon[{{1/2, 0, 0}, {1/2, 1, 0}, {1/2, 1, 1}}]}, \
       ViewPoint -> {0, -10, 0}, Boxed -> False]",
    );
    assert_eq!(polygon_count(&s), 1, "{s}");
  }

  /// The same face turned a little away from edge-on is drawn.
  #[test]
  fn nearly_edge_on_face_is_drawn() {
    let s = svg(
      "Graphics3D[{EdgeForm[None], \
       Polygon[{{0, 0, 0}, {1, 0, 0}, {1, 0, 1}}], \
       Polygon[{{1/2, 0, 0}, {0.6, 1, 0}, {0.6, 1, 1}}]}, \
       ViewPoint -> {0, -10, 0}, Boxed -> False]",
    );
    assert_eq!(polygon_count(&s), 2, "{s}");
  }

  /// An edge-on face with the default edges keeps its outline, which is
  /// what Wolfram shows of it.
  #[test]
  fn edge_on_face_keeps_its_outline() {
    let s = svg(
      "Graphics3D[{Polygon[{{1/2, 0, 0}, {1/2, 1, 0}, {1/2, 1, 1}}], \
       Polygon[{{0, 0, 0}, {1, 0, 0}, {1, 0, 1}}]}, \
       ViewPoint -> {0, -10, 0}, Boxed -> False]",
    );
    assert!(polygon_count(&s) + s.matches("<line").count() >= 2, "{s}");
  }
}

mod extracted_plot_styles {
  use super::*;

  /// A `MeshStyle` of directive lists (`{{Red, Thin}, {Blue, Thin}}`) keeps
  /// styling the mesh of a surface drawn by another graphic. Regression:
  /// each list went into the primitives as a group of its own, which left
  /// the mesh lines in the default color.
  #[test]
  fn mesh_style_lists_survive_extraction() {
    let options = "Mesh -> 2, PlotPoints -> 8, \
                   MeshStyle -> {{RGBColor[0.6, 0, 0], Thin}, \
                   {RGBColor[0, 0.2, 0.8], Thin}}";
    for plot in [
      format!(
        "ParametricPlot3D[{{u, v, u v}}, {{u, 0, 1}}, {{v, 0, 1}}, {options}]"
      ),
      format!("Plot3D[x y, {{x, 0, 1}}, {{y, 0, 1}}, {options}]"),
      format!(
        "ContourPlot3D[x + y + z, {{x, 0, 1}}, {{y, 0, 1}}, {{z, 0, 1}}, \
         Contours -> {{1.5}}, {options}]"
      ),
    ] {
      let s = svg(&format!("Graphics3D[{plot}[[1]]]"));
      for color in ["153,0,0", "0,51,204"] {
        assert!(
          s.contains(&format!("stroke=\"rgb({color})\"")),
          "{color}: {plot}"
        );
      }
    }
  }

  /// A surface with a plain `PlotStyle` color keeps the default lights when
  /// it is drawn inside a graphic lit otherwise, as a Demonstration's gray
  /// tube does. Regression: `ParametricPlot3D` left it to the outer lights.
  #[test]
  fn plain_plot_style_color_keeps_the_default_lights() {
    let plot = "ParametricPlot3D[{u, v, 0}, {u, 0, 1}, {v, 0, 1}, \
                PlotStyle -> Gray, Mesh -> None, PlotPoints -> 4]";
    let default = fills(&svg(&format!("Graphics3D[{plot}[[1]]]")));
    let relit = fills(&svg(&format!(
      "Graphics3D[{plot}[[1]], Lighting -> {{{{\"Ambient\", White}}}}]"
    )));
    assert_eq!(default, relit);
    assert!(!relit.contains("128,128,128"), "{relit:?}");
  }
}

mod directional_light_target {
  use super::*;

  /// The fills of a white square facing -y, lit from `light` in a scene
  /// whose `PlotRange` is centered on `{0, 1, 0}`.
  fn lit(light: &str) -> std::collections::BTreeSet<String> {
    fills(&svg(&format!(
      "Graphics3D[{{White, EdgeForm[], \
       Polygon[{{{{0, 0, 0}}, {{1, 0, 0}}, {{1, 0, 1}}, {{0, 0, 1}}}}]}}, \
       PlotRange -> {{{{-2, 2}}, {{0, 2}}, {{-1, 1}}}}, Boxed -> False, \
       Lighting -> {{{{\"Directional\", White, {light}}}}}]"
    )))
  }

  /// A `"Directional"` light at one scene point shines toward the middle of
  /// the scene's box: from `{0, 0, 2}` along `{0, 1, -2}`, so the square gets
  /// 1/Sqrt[5] of it. Regression: it shone toward the origin, straight down,
  /// and left the square black.
  #[test]
  fn a_single_point_shines_toward_the_middle_of_the_box() {
    let toward_middle = lit("{0, 0, 2}");
    assert!(toward_middle.contains("114,114,114"), "{toward_middle:?}");
    assert_eq!(toward_middle, lit("{{0, 0, 2}, {0, 1, 0}}"));
    // An explicit target is kept.
    let down = lit("{{0, 0, 2}, {0, 0, 0}}");
    assert!(down.contains("0,0,0"), "{down:?}");
  }
}

mod interaction_wrappers {
  use super::*;

  /// `Tooltip[g, label]` in a 3D scene draws `g` alone and marks its dots
  /// with the label, so a live widget can show it while the pointer is
  /// over them, as for a tooltip in 2D graphics.
  #[test]
  fn tooltip_marks_its_points_with_the_label() {
    let s = svg(
      "Graphics3D[{Point[{1, 1, 1}], Tooltip[Point[{0, 0, 0}], \"origin\"], \
       Tooltip[{Red, Point[{{1, 0, 0}, {0, 1, 0}}]}, \"pair\"]}]",
    );
    // The labels "origin" and "pair", hex-encoded.
    let origin = "<g id=\"woxi-tip-6f726967696e\">";
    let pair = "<g id=\"woxi-tip-70616972\">";
    assert_eq!(s.matches(origin).count(), 1, "{s}");
    assert_eq!(s.matches(pair).count(), 2, "one group per dot: {s}");
    assert_eq!(s.matches("<circle").count(), 4, "{s}");
    // Each group holds just its dot.
    let at = s.find(origin).unwrap() + origin.len();
    let inside = s[at..].trim_start();
    assert!(inside.starts_with("<circle"), "{inside}");
    assert!(
      inside
        .split_once("/>")
        .unwrap()
        .1
        .trim_start()
        .starts_with("</g>")
    );
    // The untipped dot gets no group.
    assert_eq!(s.matches("<g id=\"woxi-tip-").count(), 3, "{s}");
  }

  /// The label of a `Tooltip` is not drawn into the scene, even when it is
  /// itself a graphics primitive.
  #[test]
  fn tooltip_label_is_not_drawn() {
    let s = svg("Graphics3D[{Tooltip[Point[{0, 0, 0}], Sphere[]]}]");
    assert_eq!(polygon_count(&s), 0, "{s}");
    assert_eq!(s.matches("<circle").count(), 1, "{s}");
  }

  /// `Mouseover[g, hover]` and `StatusArea[g, text]` draw `g` only: the
  /// hover appearance replaces it only while the pointer is over it.
  #[test]
  fn mouseover_draws_its_first_argument_only() {
    let s = svg(
      "Graphics3D[{Mouseover[Point[{0, 0, 0}], Cuboid[]], \
       StatusArea[Point[{1, 1, 1}], Sphere[]]}]",
    );
    assert_eq!(polygon_count(&s), 0, "{s}");
    assert_eq!(s.matches("<circle").count(), 2, "{s}");
    assert!(!s.contains("woxi-tip-"), "{s}");
  }
}
