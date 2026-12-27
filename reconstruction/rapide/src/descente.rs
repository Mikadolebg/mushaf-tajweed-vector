//! Déplacement de noeuds jusqu'à ce que chaque pixel redonne son compte de points (moindres carrés amortis).

use crate::courbe::*;
use crate::epine::refuser;
use crate::trame::*;

const SOUS: usize = 3; // sous-points par corde
const RETENUE: f64 = 0.05;
const PAS_SOUPLE: f64 = 0.8; // px entre deux points où la régularité est mesurée
const PLI_LIBRE: f64 = 0.06; // px : variation de courbure au-delà de laquelle le relief est tenu pour voulu

/// Suite de courbes. Fermée : la dernière revient au premier noeud ; ouverte : une courbe de moins que de noeuds.
#[derive(Clone)]
pub struct Arc {
    pub noeuds: Vec<Noeud>,
    pub mobile: Vec<bool>,
    pub ferme: bool,
    pub sens: f64,
    pub signe: usize,
}

impl Arc {
    pub fn courbes(&self) -> usize {
        if self.ferme { self.noeuds.len() } else { self.noeuds.len() - 1 }
    }
    pub fn bouts(&self, v: usize) -> (&Noeud, &Noeud) {
        (&self.noeuds[v], &self.noeuds[(v + 1) % self.noeuds.len()])
    }
}

/// Pixel qui ne dit rien de ces signes.
pub const ILLISIBLE: i32 = -1;

/// Ce que la page impose dans une fenêtre : comptes à retrouver, pixels lisibles, encre déjà en place.
pub struct Cadre<'a> {
    pub f: Fenetre,
    /// compte à retrouver par pixel, ou ILLISIBLE
    pub cible: Vec<i32>,
    /// décalages d'échantillonnage : l'accord doit tenir pour chacun, la courbe se place donc au milieu de la plage permise
    pub decalages: &'a [[f64; 2]],
    /// par décalage, puis par signe présent dans les arcs : bascules des courbes figées de ce signe
    pub fond: Vec<Vec<Trame>>,
    /// par décalage : encre des autres signes
    pub autres: Vec<Trame>,
}

struct Effet {
    courbe: u32,
    ligne: u32,
    v: [f64; 8],
}

#[inline]
fn effet(t: f64, x: f64, y: f64, a: &Noeud, b: &Noeud, g: &mut [f64; 8], trigo: &[f64; 4]) {
    let p = poids(t);
    let [cs, ss, ce, se] = *trigo;
    g[0] += x * (p[0] + p[1]);
    g[1] += y * (p[0] + p[1]);
    g[2] += p[1] * a.av * (cs * y - ss * x);
    g[3] += p[1] * (cs * x + ss * y);
    g[4] += x * (p[2] + p[3]);
    g[5] += y * (p[2] + p[3]);
    g[6] -= p[2] * b.ar * (ce * y - se * x);
    g[7] -= p[2] * (ce * x + se * y);
}

fn trigo(a: &Noeud, b: &Noeud) -> [f64; 4] {
    [a.so.cos(), a.so.sin(), b.en.cos(), b.en.sin()]
}

/// Équations de régularité d'un arc : différences troisièmes de points équidistants ; aucune ne traverse un angle vif. Rend l'énergie.
fn regularite(arc: &Arc, pts: &[Vec<[f64; 2]>], premiere: usize, souple: f64, effets: &mut Vec<Effet>, e: &mut Vec<f64>) -> f64 {
    if souple == 0.0 {
        return 0.0;
    }
    let n = arc.courbes();
    let total: f64 = pts[..n].iter().flat_map(|p| p.windows(2)).map(|w| (w[1][0] - w[0][0]).norme(w[1][1] - w[0][1])).sum();
    let m = ((total / PAS_SOUPLE).round() as usize).max(8);
    let pas = total / m as f64;
    let (mut q, mut lieu) = (Vec::with_capacity(m), Vec::with_capacity(m));
    let mut s = 0.0;
    'tout: for (v, p) in pts[..n].iter().enumerate() {
        let nb = (p.len() - 1) as f64;
        for (i, w) in p.windows(2).enumerate() {
            let d = (w[1][0] - w[0][0]).norme(w[1][1] - w[0][1]);
            while q.len() as f64 * pas < s + d {
                let f = ((q.len() as f64 * pas - s) / d).clamp(0.0, 1.0);
                q.push([w[0][0] * (1.0 - f) + w[1][0] * f, w[0][1] * (1.0 - f) + w[1][1] * f]);
                lieu.push((v, (i as f64 + f) / nb));
                if q.len() == m {
                    break 'tout;
                }
            }
            s += d;
        }
    }
    let m = q.len();
    if m < 5 {
        return 0.0;
    }
    let k = arc.noeuds.len();
    let coupe = |i: usize| -> bool {
        let (a, b) = (lieu[i].0, lieu[(i + 1) % m].0);
        if i + 1 < m { (a + 1..=b).any(|v| arc.noeuds[v % k].vif) } else { (a + 1..=n + b).any(|v| arc.noeuds[v % k].vif) }
    };
    let trigos: Vec<[f64; 4]> = (0..n).map(|v| { let (a, b) = arc.bouts(v); trigo(a, b) }).collect();
    let coupes: Vec<bool> = (0..m).map(coupe).collect();
    const COEF: [f64; 4] = [-1.0, 3.0, -3.0, 1.0];
    let mut energie = 0.0;
    for r in 0..if arc.ferme { m } else { m - 3 } {
        let w = [r, (r + 1) % m, (r + 2) % m, (r + 3) % m];
        if coupes[w[0]] || coupes[w[1]] || coupes[w[2]] {
            continue;
        }
        let (mut dx, mut dy) = (0.0, 0.0);
        for v in 0..4 {
            dx += COEF[v] * q[w[v]][0];
            dy += COEF[v] * q[w[v]][1];
        }
        let (tx, ty) = (q[w[2]][0] - q[w[1]][0], q[w[2]][1] - q[w[1]][1]);
        let g = tx.norme(ty).max(1e-9);
        let (nx, ny) = (ty / g, -tx / g);
        let pli = (dx * dx + dy * dy) / (PLI_LIBRE * PLI_LIBRE);
        let p = souple / (1.0 + pli).sqrt();
        energie += souple * souple * PLI_LIBRE * PLI_LIBRE * pli.ln_1p();
        let ligne = (premiere + e.len()) as u32;
        e.push(-p * (nx * dx + ny * dy));
        for v in 0..4 {
            let (c, t) = lieu[w[v]];
            let (a, b) = arc.bouts(c);
            let mut g8 = [0.0; 8];
            effet(t, p * COEF[v] * nx, p * COEF[v] * ny, a, b, &mut g8, &trigos[c]);
            effets.push(Effet { courbe: c as u32, ligne, v: g8 });
        }
    }
    energie
}

/// Gradient conjugué préconditionné. Une inconnue figée porte le rang m : une case de plus, toujours nulle.
fn resoudre(effets: &[Effet], inconnues: &[[u32; 8]], e: &[f64], m: usize, retenue: f64) -> Vec<f64> {
    let (mut g, mut diag, mut val) = (vec![0.0; m + 1], vec![0.0; m + 1], vec![0.0; e.len()]);
    for f in effets {
        let (q, r) = (&inconnues[f.courbe as usize], e[f.ligne as usize]);
        for k in 0..8 {
            g[q[k] as usize] += f.v[k] * r;
            diag[q[k] as usize] += f.v[k] * f.v[k];
        }
    }
    g[m] = 0.0;
    let amorti: Vec<f64> = diag.iter().map(|d| retenue * d + 2e-3).collect();
    let inverse: Vec<f64> = diag.iter().zip(&amorti).map(|(d, a)| 1.0 / (d + a)).collect();
    let (mut x, mut r, mut hd) = (vec![0.0; m + 1], g, vec![0.0; m + 1]);
    let mut d: Vec<f64> = r.iter().zip(&inverse).map(|(a, b)| a * b).collect();
    let mut rz: f64 = r.iter().zip(&d).map(|(a, b)| a * b).sum();
    let but = 1e-3 * rz;
    for _ in 0..40 {
        if rz <= but || rz < 1e-14 {
            break;
        }
        val.fill(0.0);
        for f in effets {
            let q = &inconnues[f.courbe as usize];
            let mut s = 0.0;
            for k in 0..8 {
                s += f.v[k] * d[q[k] as usize];
            }
            val[f.ligne as usize] += s;
        }
        for i in 0..m {
            hd[i] = amorti[i] * d[i];
        }
        for f in effets {
            let (q, s) = (&inconnues[f.courbe as usize], val[f.ligne as usize]);
            for k in 0..8 {
                hd[q[k] as usize] += f.v[k] * s;
            }
        }
        let pas = rz / (0..m).map(|i| d[i] * hd[i]).sum::<f64>();
        let mut neuf = 0.0;
        for i in 0..m {
            x[i] += pas * d[i];
            r[i] -= pas * hd[i];
            neuf += r[i] * r[i] * inverse[i];
        }
        let b = neuf / rz;
        for i in 0..m {
            d[i] = r[i] * inverse[i] + b * d[i];
        }
        rz = neuf;
    }
    x
}

fn mettre(arc: &mut Arc, base: &[usize], d: &[f64]) {
    let k = arc.noeuds.len();
    let vieux = arc.noeuds.clone();
    for i in 0..k {
        if !arc.mobile[i] {
            continue;
        }
        let v = &d[base[i]..];
        let c = etendue(&vieux[i], &vieux[(i + 1) % k]).max(0.3);
        let p = etendue(&vieux[(i + k - 1) % k], &vieux[i]).max(0.3);
        let r = (v[0].norme(v[1]) / 0.5).max(1.0);
        let n = &mut arc.noeuds[i];
        n.x += v[0] / r;
        n.y += v[1] / r;
        let t = v[2].clamp(-0.35, 0.35);
        n.so += t;
        n.en += if n.vif { v[5].clamp(-0.35, 0.35) } else { t };
        n.av = (n.av + v[3].clamp(-0.25 * c, 0.25 * c)).clamp(0.06 * c, 0.8 * c);
        n.ar = (n.ar + v[4].clamp(-0.25 * p, 0.25 * p)).clamp(0.06 * p, 0.8 * p);
    }
}

/// Somme des virages (radians, en valeur absolue) le long d'un arc : la même pour toute forme convexe, plus grande dès que le trait hésite ou pousse une corne.
fn virages(arc: &Arc, pts: &[Vec<[f64; 2]>]) -> f64 {
    let (mut total, mut premier, mut dernier) = (0.0, None, None::<f64>);
    let mut tourner = |a: f64, b: f64| {
        let d = (b - a).rem_euclid(std::f64::consts::TAU);
        total += d.min(std::f64::consts::TAU - d);
    };
    for w in pts[..arc.courbes()].iter().flat_map(|p| p.windows(2)) {
        let (x, y) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
        if x.norme(y) < 1e-6 {
            continue;
        }
        let a = y.atan2(x);
        if let Some(b) = dernier {
            tourner(b, a);
        }
        premier = premier.or(Some(a));
        dernier = Some(a);
    }
    if let (true, Some(a), Some(b)) = (arc.ferme, premier, dernier) {
        tourner(b, a);
    }
    total
}

/// Désaccord d'une courbe : somme des carrés d'écart des pixels traversés, paramètre du pire.
#[derive(Clone, Copy)]
pub struct Desaccord {
    pub somme: f64,
    pub lieu: f64,
}

/// Écart moyen (cible - rendu) par pixel, et moyenne des sommes de carrés, sur tous les décalages.
fn ecarts(cadre: &Cadre, arcs: &[Arc], pts: &[Vec<Vec<[f64; 2]>>]) -> (Vec<f64>, f64) {
    let (h, l, part) = (cadre.f.h, cadre.f.l, 1.0 / cadre.decalages.len() as f64);
    let (mut e, mut somme) = (vec![0.0; h * l], 0.0);
    for (k, &d) in cadre.decalages.iter().enumerate() {
        let f = cadre.f.decalee(d);
        let mut tout = cadre.autres[k].clone();
        for (s, fond) in cadre.fond[k].iter().enumerate() {
            let mut t = fond.clone();
            for (a, p) in arcs.iter().zip(pts).filter(|(a, _)| a.signe == s) {
                for c in &p[..a.courbes()] {
                    t.suite(&f, c);
                }
            }
            tout.reunir(&t);
        }
        for y in 0..h {
            for x in 0..l {
                let voulu = cadre.cible[y * l + x];
                if voulu == ILLISIBLE {
                    continue;
                }
                let d = voulu - tout.compte(x, y);
                if d != 0 {
                    e[y * l + x] += part * d as f64;
                    somme += part * (d * d) as f64;
                }
            }
        }
    }
    (e, somme)
}

fn derouler_arcs(arcs: &[Arc], nb: &[Vec<usize>], pts: &mut [Vec<Vec<[f64; 2]>>]) {
    for ((a, n), p) in arcs.iter().zip(nb).zip(pts.iter_mut()) {
        for v in 0..a.courbes() {
            let (x, y) = a.bouts(v);
            derouler(x, y, n[v], &mut p[v]);
        }
    }
}

/// Effets des courbes sur les pixels traversés, écarts correspondants et désaccord par courbe (numérotées à la suite d'un arc à l'autre).
fn effets_de(f: &Fenetre, arcs: &[Arc], pts: &[Vec<Vec<[f64; 2]>>], e: &[f64]) -> (Vec<Effet>, Vec<f64>, Vec<Desaccord>) {
    let mut rang = vec![u32::MAX; f.h * f.l];
    let (mut effets, mut lignes, mut notes) = (Vec::<Effet>::new(), Vec::new(), Vec::new());
    for (arc, p) in arcs.iter().zip(pts) {
        for v in 0..arc.courbes() {
            let (a, b) = arc.bouts(v);
            let tg = trigo(a, b);
            let (id, debut, nb) = (notes.len() as u32, effets.len(), p[v].len() - 1);
            let (mut note, mut pire) = (Desaccord { somme: 0.0, lieu: 0.5 }, 0.0);
            for (s, w) in p[v].windows(2).enumerate() {
                let k = arc.sens / SOUS as f64;
                let (nx, ny) = (k * (w[1][1] - w[0][1]), -k * (w[1][0] - w[0][0]));
                for z in 0..SOUS {
                    let g = (z as f64 + 0.5) / SOUS as f64;
                    let x = (w[0][0] * (1.0 - g) + w[1][0] * g - f.x0).floor().clamp(0.0, f.l as f64 - 1.0) as usize;
                    let y = (w[0][1] * (1.0 - g) + w[1][1] * g - f.y0).floor().clamp(0.0, f.h as f64 - 1.0) as usize;
                    let case = y * f.l + x;
                    if rang[case] == u32::MAX {
                        rang[case] = lignes.len() as u32;
                        lignes.push(e[case] / POINTS);
                    }
                    let t = (s as f64 + g) / nb as f64;
                    if effets.len() == debut || effets.last().unwrap().ligne != rang[case] {
                        effets.push(Effet { courbe: id, ligne: rang[case], v: [0.0; 8] });
                        note.somme += e[case] * e[case];
                        if e[case].abs() > pire {
                            pire = e[case].abs();
                            note.lieu = t;
                        }
                    }
                    effet(t, nx, ny, a, b, &mut effets.last_mut().unwrap().v, &tg);
                }
            }
            notes.push(note);
        }
    }
    (effets, lignes, notes)
}

/// Laisse dans `arcs` le meilleur état trouvé ; rend (somme des carrés d'écart, coût des virages, désaccord par courbe).
pub fn descendre(arcs: &mut [Arc], cadre: &Cadre, tours: usize, souple: f64, virage: f64) -> (f64, f64, Vec<Desaccord>) {
    let mut base: Vec<Vec<usize>> = Vec::new();
    let mut m = 0;
    for a in arcs.iter() {
        base.push(a.noeuds.iter().zip(&a.mobile).map(|(n, &mob)| {
            let b = m;
            if mob {
                m += if n.vif { 6 } else { 5 };
            }
            b
        }).collect());
    }
    let mut inconnues = Vec::new();
    let mut premier = Vec::new();
    for (a, b) in arcs.iter().zip(&base) {
        premier.push(inconnues.len() as u32);
        for v in 0..a.courbes() {
            let (i, j) = (v, (v + 1) % a.noeuds.len());
            let mut q = [m as u32; 8];
            if a.mobile[i] {
                for k in 0..4 {
                    q[k] = (b[i] + k) as u32;
                }
            }
            if a.mobile[j] {
                let c = b[j];
                q[4] = c as u32;
                q[5] = c as u32 + 1;
                q[6] = (c + if a.noeuds[j].vif { 5 } else { 2 }) as u32;
                q[7] = c as u32 + 4;
            }
            inconnues.push(q);
        }
    }
    let nb: Vec<Vec<usize>> = arcs.iter().map(|a| (0..a.courbes()).map(|v| { let (x, y) = a.bouts(v); cordes(x, y) }).collect()).collect();
    let mut pts: Vec<Vec<Vec<[f64; 2]>>> = arcs.iter().map(|a| vec![Vec::new(); a.courbes()]).collect();
    let mut garde: Vec<Arc> = arcs.to_vec();
    let (mut mieux, mut carres, mut tourne_mieux, mut notes_mieux) = (f64::INFINITY, 0.0, 0.0, Vec::new());
    let (mut sterile, mut retenue) = (0, RETENUE);
    for t in 0..=tours {
        derouler_arcs(arcs, &nb, &mut pts);
        let (e, somme) = ecarts(cadre, arcs, &pts);
        let (mut effets, mut lignes, notes) = effets_de(&cadre.f, arcs, &pts, &e);
        let mut energie = 0.0;
        for (k, a) in arcs.iter().enumerate() {
            let (de, mut r) = (effets.len(), Vec::new());
            energie += regularite(a, &pts[k], lignes.len(), souple, &mut effets, &mut r);
            for f in &mut effets[de..] {
                f.courbe += premier[k];
            }
            lignes.append(&mut r);
        }
        let tourne = virage * arcs.iter().zip(&pts).map(|(a, p)| virages(a, p)).sum::<f64>();
        let cout = somme + POINTS * POINTS * energie + tourne;
        if cout < mieux {
            sterile = if cout < mieux - 0.5 { 0 } else { sterile + 1 };
            (mieux, carres, tourne_mieux, notes_mieux) = (cout, somme, tourne, notes);
            garde.clone_from_slice(arcs);
        } else {
            sterile += 1;
            retenue = (retenue * 1.6f64).min(2.0);
        }
        if t == tours || sterile > 3 {
            break;
        }
        let d = resoudre(&effets, &inconnues, &lignes, m, retenue);
        for (a, b) in arcs.iter_mut().zip(&base) {
            let avant = a.noeuds.clone();
            mettre(a, b, &d);
            refuser(a, &avant);
        }
    }
    arcs.clone_from_slice(&garde);
    (carres, tourne_mieux, notes_mieux)
}
