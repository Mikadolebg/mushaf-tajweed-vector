//! Un groupe de signes voisins : ajustement d'ensemble, reprises locales, puis retrait des noeuds superflus.

use crate::courbe::*;
use crate::descente::*;
use crate::trame::*;

pub const COURT: f64 = 2.2; // px : une courbe plus courte n'est plus coupée, son noeud le plus proche devient un angle
pub const LOURD: f64 = 30.0;
pub const VOISINS: usize = 2; // noeuds déplacés de part et d'autre d'une reprise

#[derive(Clone, Copy)]
pub struct Reglages {
    pub souple: f64,
    /// somme des carrés d'écart (en seizièmes) qui fait reprendre une courbe
    pub exces: f64,
    /// baisse minimale de cette somme pour garder un noeud de plus
    pub gain: f64,
    pub passes: usize,
    pub tours: usize,
    pub tours_locaux: usize,
    /// 1 : essayer de retirer chaque noeud
    pub alleger: bool,
    /// px : l'accord doit tenir pour des points d'échantillonnage décalés d'autant
    pub marge: f64,
    /// coût d'un radian de virage, en carrés d'écart
    pub virage: f64,
}

impl Reglages {
    pub fn decalages(&self) -> Vec<[f64; 2]> {
        let m = self.marge;
        if m == 0.0 { vec![[0.0; 2]] } else { vec![[m, m], [m, -m], [-m, m], [-m, -m]] }
    }
}

#[derive(Clone)]
pub struct Contour {
    pub noeuds: Vec<Noeud>,
    pub sens: f64,
    pub signe: usize,
}

pub struct Groupe<'a> {
    pub h: usize,
    pub l: usize,
    pub cible: &'a [u8],
    pub domaine: &'a [u8],
    pub contours: Vec<Contour>,
}

fn entier(c: &Contour) -> Arc {
    Arc { noeuds: c.noeuds.clone(), mobile: vec![true; c.noeuds.len()], ferme: true, sens: c.sens, signe: c.signe }
}

impl Groupe<'_> {
    pub fn signes(&self) -> usize {
        self.contours.iter().map(|c| c.signe + 1).max().unwrap_or(0)
    }

    /// Comptes à retrouver dans une fenêtre aux bords entiers.
    fn vue(&self, f: &Fenetre) -> Vec<i32> {
        let (dx, dy) = (f.x0 as usize, f.y0 as usize);
        (0..f.h * f.l).map(|i| {
            let j = (i / f.l + dy) * self.l + i % f.l + dx;
            if self.domaine[j] != 0 { self.cible[j] as i32 } else { ILLISIBLE }
        }).collect()
    }

    /// Descente de tous les noeuds ensemble.
    pub fn ensemble(&mut self, r: &Reglages, tours: usize) -> Vec<Vec<Desaccord>> {
        let f = Fenetre { x0: 0.0, y0: 0.0, h: self.h, l: self.l };
        let mut arcs: Vec<Arc> = self.contours.iter().map(entier).collect();
        let ds = r.decalages();
        let cadre = Cadre { f, cible: self.vue(&f), decalages: &ds, fond: vec![vec![Trame::vide(&f); self.signes()]; ds.len()], autres: vec![Trame::vide(&f); ds.len()] };
        let (_, _, notes) = descendre(&mut arcs, &cadre, tours, r.souple, r.virage);
        let mut suite = notes.into_iter();
        let par_contour = arcs.iter().map(|a| suite.by_ref().take(a.courbes()).collect()).collect();
        for (c, a) in self.contours.iter_mut().zip(arcs) {
            c.noeuds = a.noeuds;
        }
        par_contour
    }

    /// Reprend les noeuds `neufs` (contour k) autour du rang c. Rend les noeuds repris, la somme des carrés d'écart et le coût des virages, avant et après.
    pub fn sur_place(&self, k: usize, neufs: &[Noeud], c: usize, r: &Reglages) -> Option<(Vec<Noeud>, [f64; 4])> {
        let n = neufs.len();
        let ferme = n <= 2 * VOISINS + 4;
        let rangs: Vec<usize> = if ferme { (0..n).collect() } else { (0..2 * VOISINS + 5).map(|i| (c + n + i - VOISINS - 2) % n).collect() };
        let mobile: Vec<bool> = (0..rangs.len()).map(|i| ferme || (2..=2 * VOISINS + 2).contains(&i)).collect();
        let modele = &self.contours[k];
        let arc = Arc { noeuds: rangs.iter().map(|&i| neufs[i]).collect(), mobile, ferme, sens: modele.sens, signe: 0 };
        // fenêtre : les courbes qui bougent, et deux pixels autour
        let (mut b, mut pts) = ([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], Vec::new());
        for v in 0..arc.courbes() {
            let (x, y) = arc.bouts(v);
            if !ferme && (v == 0 || v + 1 == arc.courbes()) {
                continue;
            }
            derouler(x, y, cordes(x, y), &mut pts);
            for p in &pts {
                b = [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])];
            }
        }
        let (x0, y0) = ((b[0].floor() - 2.0).max(0.0), (b[1].floor() - 2.0).max(0.0));
        let (x1, y1) = ((b[2].ceil() + 2.0).min(self.l as f64), (b[3].ceil() + 2.0).min(self.h as f64));
        if x1 - x0 < 2.0 || y1 - y0 < 2.0 {
            return None;
        }
        let f = Fenetre { x0, y0, h: (y1 - y0) as usize, l: (x1 - x0) as usize };
        // encre figée : le reste de ce signe, puis les autres signes
        let ds = r.decalages();
        let vues: Vec<Fenetre> = ds.iter().map(|&d| f.decalee(d)).collect();
        let (mut fond, mut autres) = (vec![vec![Trame::vide(&f)]; ds.len()], vec![Trame::vide(&f); ds.len()]);
        for s in 0..self.signes() {
            let mut t = vec![Trame::vide(&f); ds.len()];
            for (i, c2) in self.contours.iter().enumerate().filter(|(_, c2)| c2.signe == s) {
                let liste: &[Noeud] = if i == k { neufs } else { &c2.noeuds };
                for v in 0..liste.len() {
                    if i == k && (ferme || (0..arc.courbes()).any(|w| rangs[w] == v)) {
                        continue;
                    }
                    let (x, y) = (&liste[v], &liste[(v + 1) % liste.len()]);
                    let (haut, bas) = (x.y.min(y.y) - x.av - y.ar, x.y.max(y.y) + x.av + y.ar);
                    if bas < f.y0 - 1.0 || haut > f.y0 + f.h as f64 + 1.0 {
                        continue;
                    }
                    derouler(x, y, cordes(x, y), &mut pts);
                    for (t, vue) in t.iter_mut().zip(&vues) {
                        t.suite(vue, &pts);
                    }
                }
            }
            for (q, t) in t.into_iter().enumerate() {
                if s == modele.signe { fond[q][0] = t } else { autres[q].reunir(&t) }
            }
        }
                let cadre = Cadre { f, cible: self.vue(&f), decalages: &ds, fond, autres };
        // état de départ, puis descente
        let mut arcs = [arc];
        let (avant, tension, _) = descendre(&mut arcs, &cadre, 0, r.souple, r.virage);
        let (apres, tension2, _) = descendre(&mut arcs, &cadre, r.tours_locaux, r.souple, r.virage);
        let mut sortie = neufs.to_vec();
        for (i, n) in rangs.iter().zip(&arcs[0].noeuds) {
            sortie[*i] = *n;
        }
        Some((sortie, [avant, tension, apres, tension2]))
    }

    /// Coupe la courbe i du contour k (ou change en angle le noeud d'une courbe déjà courte) si les pixels y gagnent.
    fn reprendre(&mut self, k: usize, i: usize, lieu: f64, r: &Reglages) -> Option<bool> {
        let mut neufs = self.contours[k].noeuds.clone();
        let j = (i + 1) % neufs.len();
        let coupe = etendue(&neufs[i], &neufs[j]) >= COURT;
        let c = if coupe {
            let (a, m, b) = couper(&neufs[i], &neufs[j], lieu.clamp(0.3, 0.7));
            neufs[i] = a;
            neufs[j] = if i == j { Noeud { av: a.av, ..b } } else { b };
            neufs.insert(i + 1, m);
            i + 1
        } else {
            let c = if lieu < 0.5 { i } else { j };
            if neufs[c].vif {
                return None;
            }
            neufs[c].vif = true;
            c
        };
        let (sortie, [avant, v0, apres, v1]) = self.sur_place(k, &neufs, c, r)?;
        let exige = if avant >= LOURD { 0.0 } else { r.gain };          // très loin du compte : un noeud de plus est gardé même s'il ne paie pas tout de suite
        if apres + v1 > avant + v0 - exige {
            return None;
        }
        self.contours[k].noeuds = sortie;
        Some(coupe)
    }

    /// Retire le noeud i du contour k si la courbe s'en passe : pas un pixel de plus en désaccord.
    fn retirer(&mut self, k: usize, i: usize, r: &Reglages) -> bool {
        let vieux = &self.contours[k].noeuds;
        let n = vieux.len();
        let (g, d) = ((i + n - 1) % n, (i + 1) % n);
        let (a, b) = fondre(&vieux[g], &vieux[i], &vieux[d]);
        let mut neufs = vieux.clone();
        neufs[g] = a;
        neufs[d] = b;
        neufs.remove(i);
        let c = if g > i { g - 1 } else { g };
        // le désaccord de référence est celui du tracé actuel, sur la même fenêtre : on le mesure sans rien déplacer
        let fige = Reglages { tours_locaux: 0, ..*r };
        let (Some((_, [reference, ..])), Some((sortie, [_, _, apres, _]))) = (self.sur_place(k, vieux, i, &fige), self.sur_place(k, &neufs, c, r)) else {
            return false;
        };
        let somme = |noeuds: &[Noeud]| -> f64 {
            let mut essai = Groupe { h: self.h, l: self.l, cible: self.cible, domaine: self.domaine, contours: self.contours.clone() };
            essai.contours[k].noeuds = noeuds.to_vec();
            essai.ecarts().iter().map(|&e| (e as f64).powi(2)).sum()
        };
        if apres > reference + 1.0 || somme(&sortie) > somme(vieux) {
            return false;
        }
        self.contours[k].noeuds = sortie;
        true
    }

    /// Écarts (cible - rendu) par pixel lisible.
    pub fn ecarts(&self) -> Vec<i8> {
        let f = Fenetre { x0: 0.0, y0: 0.0, h: self.h, l: self.l };
        let (mut tout, mut pts) = (Trame::vide(&f), Vec::new());
        for s in 0..self.signes() {
            let mut t = Trame::vide(&f);
            for c in self.contours.iter().filter(|c| c.signe == s) {
                for v in 0..c.noeuds.len() {
                    let (x, y) = (&c.noeuds[v], &c.noeuds[(v + 1) % c.noeuds.len()]);
                    derouler(x, y, cordes(x, y), &mut pts);
                    t.suite(&f, &pts);
                }
            }
            tout.reunir(&t);
        }
        (0..self.h * self.l).map(|i| if self.domaine[i] != 0 { (self.cible[i] as i32 - tout.compte(i % self.l, i / self.l)) as i8 } else { 0 }).collect()
    }

    pub fn ajuster(&mut self, r: &Reglages) {
        self.ensemble(r, r.tours);
        let mut essais: Vec<Vec<usize>> = self.contours.iter().map(|c| vec![0; c.noeuds.len()]).collect();
        let mut gardes = 0;
        for passe in 0..r.passes {
            let notes = self.ensemble(r, if gardes == 0 { 0 } else { r.tours });
            gardes = 0;
            for k in 0..self.contours.len() {
                for i in (0..notes[k].len()).rev() {            // du dernier au premier : un noeud de plus ne décale que la suite
                    if notes[k][i].somme < r.exces || essais[k][i] > passe / 2 {
                        continue;
                    }
                    match self.reprendre(k, i, notes[k][i].lieu, r) {
                        None => essais[k][i] += 1,
                        Some(coupe) => {
                            gardes += 1;
                            if coupe {
                                essais[k].insert(i + 1, 0);
                            }
                        }
                    }
                }
            }
            if gardes == 0 && passe % 2 == 1 {
                break;
            }
        }
        if r.alleger {
            for k in 0..self.contours.len() {
                let mut i = 0;
                while i < self.contours[k].noeuds.len() && self.contours[k].noeuds.len() > 3 {
                    if self.contours[k].noeuds[i].vif || !self.retirer(k, i, r) {
                        i += 1;
                    }
                }
            }
        }
    }
}
