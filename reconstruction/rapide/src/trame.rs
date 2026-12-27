//! Rendu exact au procédé de l'éditeur : 4 x 4 points par pixel, règle paire-impaire, un bit par point.

pub const COTE: usize = 4;
pub const POINTS: f64 = 16.0;

/// Fenêtre de h x l pixels dont le coin est en (x0, y0).
#[derive(Clone, Copy, Debug)]
pub struct Fenetre {
    pub x0: f64,
    pub y0: f64,
    pub h: usize,
    pub l: usize,
}

impl Fenetre {
    /// Mêmes pixels, points d'échantillonnage décalés de (dx, dy).
    pub fn decalee(&self, d: [f64; 2]) -> Self {
        Fenetre { x0: self.x0 - d[0], y0: self.y0 - d[1], ..*self }
    }
}

#[derive(Clone)]
pub struct Trame {
    mots: usize,
    bits: Vec<u64>,
}

impl Trame {
    pub fn vide(f: &Fenetre) -> Self {
        let mots = (f.l * COTE).div_ceil(64);
        Trame { mots, bits: vec![0; mots * f.h * COTE] }
    }

    /// Bascule tous les points à droite de l'arête a -> b.
    pub fn arete(&mut self, f: &Fenetre, a: [f64; 2], b: [f64; 2]) {
        let k = COTE as f64;
        let (mut xa, mut ya) = ((a[0] - f.x0) * k - 0.5, (a[1] - f.y0) * k - 0.5);
        let (mut xb, mut yb) = ((b[0] - f.x0) * k - 0.5, (b[1] - f.y0) * k - 0.5);
        if ya == yb {
            return;
        }
        if ya > yb {
            std::mem::swap(&mut xa, &mut xb);
            std::mem::swap(&mut ya, &mut yb);
        }
        let haut = (f.h * COTE) as f64;
        let (debut, fin) = (ya.ceil().max(0.0), yb.ceil().min(haut));
        if debut >= fin {
            return;
        }
        let pente = (xb - xa) / (yb - ya);
        for r in debut as usize..fin as usize {
            let c = (xa + (r as f64 - ya) * pente).ceil().max(0.0) as usize;
            if c >= f.l * COTE {
                continue;
            }
            let ligne = &mut self.bits[r * self.mots..(r + 1) * self.mots];
            ligne[c / 64] ^= !0u64 << (c % 64);
            for m in &mut ligne[c / 64 + 1..] {
                *m ^= !0;
            }
        }
    }

    pub fn suite(&mut self, f: &Fenetre, pts: &[[f64; 2]]) {
        for w in pts.windows(2) {
            self.arete(f, w[0], w[1]);
        }
    }

    pub fn reunir(&mut self, autre: &Trame) {
        for (a, b) in self.bits.iter_mut().zip(&autre.bits) {
            *a |= b;
        }
    }

    /// Points couverts du pixel (x, y).
    pub fn compte(&self, x: usize, y: usize) -> i32 {
        let c = x * COTE;
        (0..COTE).map(|r| ((self.bits[(y * COTE + r) * self.mots + c / 64] >> (c % 64)) & 0xF).count_ones() as i32).sum()
    }
}
