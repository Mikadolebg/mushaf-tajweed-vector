//! Noeuds d'un contour et leurs courbes de Bézier.

/// Longueur du vecteur (self, y), sans les précautions de `hypot`, inutiles à ces échelles et bien plus lentes.
pub trait Norme {
    fn norme(self, y: f64) -> f64;
}

impl Norme for f64 {
    #[inline(always)]
    fn norme(self, y: f64) -> f64 {
        (self * self + y * y).sqrt()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Noeud {
    pub x: f64,
    pub y: f64,
    /// direction de départ et direction d'arrivée (égales si le noeud est lisse)
    pub so: f64,
    pub en: f64,
    /// longueur des poignées après et avant
    pub av: f64,
    pub ar: f64,
    pub vif: bool,
}

pub fn distance(a: &Noeud, b: &Noeud) -> f64 {
    (a.x - b.x).norme(a.y - b.y)
}

pub fn cubique(a: &Noeud, b: &Noeud) -> [[f64; 2]; 4] {
    [
        [a.x, a.y],
        [a.x + a.av * a.so.cos(), a.y + a.av * a.so.sin()],
        [b.x - b.ar * b.en.cos(), b.y - b.ar * b.en.sin()],
        [b.x, b.y],
    ]
}

pub fn poids(t: f64) -> [f64; 4] {
    let u = 1.0 - t;
    [u * u * u, 3.0 * t * u * u, 3.0 * t * t * u, t * t * t]
}

/// Longueur approchée de la courbe a -> b : une boucle presque fermée est bien plus longue que sa corde.
pub fn etendue(a: &Noeud, b: &Noeud) -> f64 {
    let c = cubique(a, b);
    let milieu = (c[2][0] - c[1][0]).norme(c[2][1] - c[1][1]);
    (a.av + milieu + b.ar + distance(a, b)) / 2.0
}

/// Nombre de cordes : la ligne brisée s'écarte de la courbe de moins de FLECHE.
pub fn cordes(a: &Noeud, b: &Noeud) -> usize {
    const FLECHE: f64 = 0.003; // px
    let c = cubique(a, b);
    let d = |i: usize| (c[i][0] - 2.0 * c[i + 1][0] + c[i + 2][0]).norme(c[i][1] - 2.0 * c[i + 1][1] + c[i + 2][1]);
    let courbure = (0.75 * d(0).max(d(1)) / FLECHE).sqrt();
    (courbure.max(etendue(a, b)).ceil() as usize).clamp(3, 64)
}

/// n + 1 points de la courbe a -> b, extrémités comprises.
pub fn derouler(a: &Noeud, b: &Noeud, n: usize, pts: &mut Vec<[f64; 2]>) {
    let c = cubique(a, b);
    pts.clear();
    for s in 0..=n {
        let p = poids(s as f64 / n as f64);
        pts.push([
            p[0] * c[0][0] + p[1] * c[1][0] + p[2] * c[2][0] + p[3] * c[3][0],
            p[0] * c[0][1] + p[1] * c[1][1] + p[2] * c[2][1] + p[3] * c[3][1],
        ]);
    }
}

/// Coupe a -> b au paramètre t sans changer de tracé : (a, neuf, b).
pub fn couper(a: &Noeud, b: &Noeud, t: f64) -> (Noeud, Noeud, Noeud) {
    let q = cubique(a, b);
    let m = |p: [f64; 2], r: [f64; 2]| [p[0] * (1.0 - t) + r[0] * t, p[1] * (1.0 - t) + r[1] * t];
    let d = |p: [f64; 2], r: [f64; 2]| (p[0] - r[0]).norme(p[1] - r[1]).max(0.05);
    let (u, v, w) = (m(q[0], q[1]), m(q[1], q[2]), m(q[2], q[3]));
    let (e, f) = (m(u, v), m(v, w));
    let c = m(e, f);
    let angle = (f[1] - e[1]).atan2(f[0] - e[0]);
    let neuf = Noeud { x: c[0], y: c[1], so: angle, en: angle, av: d(f, c), ar: d(c, e), vif: false };
    (Noeud { av: d(u, q[0]), ..*a }, neuf, Noeud { ar: d(q[3], w), ..*b })
}

/// Courbe unique proche de a -> m -> b, pour essayer de se passer de m.
pub fn fondre(a: &Noeud, m: &Noeud, b: &Noeud) -> (Noeud, Noeud) {
    let (g, d) = (a.av + m.ar + distance(a, m), m.av + b.ar + distance(m, b));
    let t = (g / (g + d)).clamp(0.1, 0.9);
    (Noeud { av: a.av / t, ..*a }, Noeud { ar: b.ar / (1.0 - t), ..*b })
}
