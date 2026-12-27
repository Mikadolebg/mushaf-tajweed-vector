//! Même calcul que rapide/, réparti autrement : à chaque lot, des milliers de reprises locales indépendantes sont confiées au GPU (noyau.cu).
//!
//! Dans un même lot, deux arcs d'un contour ne partagent aucun noeud mobile et laissent entre eux un noeud figé. Une reprise trop grande pour le GPU
//! est faite ici, par le code du processeur.

use rapide::courbe::*;
use rapide::groupe::*;
use std::slice::from_raw_parts;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const NN: usize = 2 * VOISINS + 5;
const HM: usize = 120; // px : plus grande fenêtre admise par le GPU
const LM: usize = 192;
const ILLISIBLE: u8 = 255;
const JUSTE: f64 = 0.3; // somme des carrés d'écart en deçà de laquelle un arc est laissé tel quel

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Entree {
    n: [[f32; 6]; NN],
    vif: [i32; NN],
    mobile: [i32; NN],
    nn: i32,
    ferme: i32,
    sens: f32,
    h: i32,
    l: i32,
    mots: i32,
    fond: i32,
    autres: i32,
    cible: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Sortie {
    n: [[f32; 6]; NN],
    avant: f32,
    virage_avant: f32,
    cout_avant: f32,
    apres: f32,
    virage_apres: f32,
    cout_apres: f32,
    etat: i32,
}

/// Ce qu'une reprise change si elle est gardée.
struct Reprise {
    groupe: usize,
    contour: usize,
    /// courbe d'origine : son compteur d'essais
    courbe: usize,
    centre: usize,
    noeuds: Vec<Noeud>,
    rangs: Vec<usize>,
    origine: [f64; 2],
    coupe: bool,
    /// simple détente : gardée dès qu'elle améliore le coût, sans noeud de plus
    libre: bool,
}

#[derive(Default)]
struct Lot {
    entrees: Vec<Entree>,
    reprises: Vec<Reprise>,
    trames: Vec<u32>,
    cibles: Vec<u8>,
}

struct Suivi {
    groupe: Groupe<'static>,
    essais: Vec<Vec<usize>>,
    /// image et désaccord (somme, lieu) par contour et par courbe, tant que rien n'a bougé
    image: Option<(Image, Vec<Vec<(f64, f64)>>)>,
    /// les désaccords par courbe sont à relire dans l'image
    a_noter: bool,
    /// contours modifiés depuis la dernière détente
    change: Vec<bool>,
}

pub struct Atelier {
    suivis: Vec<Mutex<Suivi>>,
    r: Reglages,
    /// un lot par fil, puis le lot réuni : gardés d'un appel à l'autre, leur mémoire resservant telle quelle
    miens: Vec<Mutex<Lot>>,
    lot: Lot,
}

/// Bascule, dans une fenêtre de mots entiers, les points à droite de l'arête a -> b. Tout est calculé dans le repère du groupe : la même arête, tracée deux
/// fois, s'annule donc exactement, quelle que soit la fenêtre.
#[derive(Clone, Copy)]
struct Vue {
    rang: usize, // premier rang de points
    mot: usize,
    rangs: usize,
    mots: usize,
}

fn arete(t: &mut [u32], v: &Vue, a: [f64; 2], b: [f64; 2], d: [f64; 2]) {
    let (mut xa, mut ya) = ((a[0] + d[0]) * 4.0 - 0.5, (a[1] + d[1]) * 4.0 - 0.5);
    let (mut xb, mut yb) = ((b[0] + d[0]) * 4.0 - 0.5, (b[1] + d[1]) * 4.0 - 0.5);
    if ya == yb {
        return;
    }
    if ya > yb {
        std::mem::swap(&mut xa, &mut xb);
        std::mem::swap(&mut ya, &mut yb);
    }
    let (debut, fin) = (ya.ceil().max(v.rang as f64), yb.ceil().min((v.rang + v.rangs) as f64));
    if debut >= fin {
        return;
    }
    let p = (xb - xa) / (yb - ya);
    for r in debut as usize..fin as usize {
        let c = (xa + (r as f64 - ya) * p).ceil().max((v.mot * 32) as f64) as usize - v.mot * 32;
        if c >= 32 * v.mots {
            continue;
        }
        let g = &mut t[(r - v.rang) * v.mots..(r - v.rang + 1) * v.mots];
        g[c / 32] ^= !0u32 << (c % 32);
        for m in &mut g[c / 32 + 1..] {
            *m ^= !0;
        }
    }
}

/// Points couverts par chaque signe d'un groupe, pour chaque décalage, et écart moyen par pixel.
struct Image {
    vue: Vue,
    signes: Vec<Vec<Vec<u32>>>, // signe, décalage, mots
    ecarts: Vec<f32>,
}

impl Image {
    fn de(g: &Groupe, ds: &[[f64; 2]]) -> Self {
        let vue = Vue { rang: 0, mot: 0, rangs: 4 * g.h, mots: (4 * g.l).div_ceil(32) };
        let mut signes = vec![vec![vec![0u32; vue.rangs * vue.mots]; ds.len()]; g.signes()];
        let mut pts = Vec::new();
        for c in &g.contours {
            for v in 0..c.noeuds.len() {
                let (x, y) = (&c.noeuds[v], &c.noeuds[(v + 1) % c.noeuds.len()]);
                derouler(x, y, cordes(x, y), &mut pts);
                for (k, d) in ds.iter().enumerate() {
                    for w in pts.windows(2) {
                        arete(&mut signes[c.signe][k], &vue, w[0], w[1], *d);
                    }
                }
            }
        }
        let mut image = Image { vue, signes, ecarts: vec![0f32; g.h * g.l] };
        image.mesurer(g, 0, 0, g.l, g.h);
        image
    }

    /// Refait les écarts des pixels de [x0, x1[ x [y0, y1[.
    fn mesurer(&mut self, g: &Groupe, x0: usize, y0: usize, x1: usize, y1: usize) {
        let nk = self.signes[0].len();
        for y in y0..y1.min(g.h) {
            for x in x0..x1.min(g.l) {
                let i = y * g.l + x;
                if g.domaine[i] == 0 {
                    continue;
                }
                let mut total = 0;
                for k in 0..nk {
                    for r in 0..4 {
                        let q = (y * 4 + r) * self.vue.mots + x / 8;
                        total += ((self.signes.iter().fold(0, |a, s| a | s[k][q]) >> (4 * (x % 8))) & 0xF).count_ones() as i32;
                    }
                }
                self.ecarts[i] = g.cible[i] as f32 - total as f32 / nk as f32;
            }
        }
    }

    /// Remplace un contour par un autre : seules les courbes qui diffèrent sont effacées (retracées une seconde fois) puis tracées.
    fn remplacer(&mut self, g: &Groupe, signe: usize, vieux: &[Noeud], neufs: &[Noeud], ds: &[[f64; 2]]) {
        let commun = vieux.len().min(neufs.len());
        let tete = (0..commun).take_while(|&i| vieux[i] == neufs[i]).count();
        let queue = (0..commun - tete).take_while(|&i| vieux[vieux.len() - 1 - i] == neufs[neufs.len() - 1 - i]).count();
        let (mut b, mut pts) = ([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], Vec::new());
        for liste in [vieux, neufs] {
            let n = liste.len();
            // courbes dont un bout au moins a changé ; la dernière revient au premier noeud
            for v in (0..n).filter(|&v| !(v + 1 < tete || v >= n - queue && (v + 1 < n || tete > 0))) {
                let (x, y) = (&liste[v], &liste[(v + 1) % n]);
                derouler(x, y, cordes(x, y), &mut pts);
                for p in &pts {
                    b = [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])];
                }
                for (k, d) in ds.iter().enumerate() {
                    for w in pts.windows(2) {
                        arete(&mut self.signes[signe][k], &self.vue, w[0], w[1], *d);
                    }
                }
            }
        }
        if b[0] <= b[2] {
            let bas = |v: f64| (v - 1.0).max(0.0) as usize;
            let haut = |v: f64| (v + 2.0).max(0.0) as usize;
            self.mesurer(g, bas(b[0]), bas(b[1]), haut(b[2]), haut(b[3]));
        }
    }

    /// (somme des carrés d'écart des pixels traversés, paramètre du pire) de la courbe x -> y.
    fn desaccord(&self, l: usize, x: &Noeud, y: &Noeud, pts: &mut Vec<[f64; 2]>) -> (f64, f64) {
        let n = cordes(x, y);
        derouler(x, y, n, pts);
        let (mut somme, mut lieu, mut pire, mut dernier) = (0.0, 0.5, 0.0, usize::MAX);
        let h = self.ecarts.len() / l;
        for (s, w) in pts.windows(2).enumerate() {
            for z in 0..3 {
                let f = (z as f64 + 0.5) / 3.0;
                let a = (w[0][0] * (1.0 - f) + w[1][0] * f).floor().clamp(0.0, l as f64 - 1.0) as usize;
                let b = (w[0][1] * (1.0 - f) + w[1][1] * f).floor().clamp(0.0, h as f64 - 1.0) as usize;
                if b * l + a == dernier {
                    continue;
                }
                dernier = b * l + a;
                let e = self.ecarts[dernier].abs() as f64;
                somme += e * e;
                if e > pire {
                    (pire, lieu) = (e, (s as f64 + f) / n as f64);
                }
            }
        }
        (somme, lieu)
    }
}

/// Noeuds de l'arc autour de c, et ceux qui bougent : (rangs, mobiles, contour entier).
fn arc_autour(n: usize, c: usize) -> (Vec<usize>, Vec<bool>, bool) {
    if n <= 2 * VOISINS + 4 {
        return ((0..n).collect(), vec![true; n], true);
    }
    let rangs = (0..NN).map(|i| (c + n + i - VOISINS - 2) % n).collect();
    (rangs, (0..NN).map(|i| mobile(NN, i)).collect(), false)
}

impl Lot {
    /// Ajoute l'essai de `noeuds` (contour k) autour de c ; le rend s'il dépasse les tableaux du GPU. `image` : celle du groupe, avant l'essai.
    fn ajouter(&mut self, g: &Groupe, image: &Image, r: &Reglages, mut reprise: Reprise) -> Result<(), Reprise> {
        let (k, liste) = (reprise.contour, &reprise.noeuds);
        let (rangs, mobile, ferme) = arc_autour(liste.len(), reprise.centre);
        let courbes = if ferme { rangs.len() } else { rangs.len() - 1 };
        let bout = |v: usize| (&liste[rangs[v]], &liste[rangs[(v + 1) % rangs.len()]]);
        let (mut b, mut pts) = ([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], Vec::new());
        for v in 0..courbes {
            if !ferme && (v == 0 || v + 1 == courbes) {
                continue;
            }
            let (x, y) = bout(v);
            derouler(x, y, cordes(x, y), &mut pts);
            for p in &pts {
                b = [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])];
            }
        }
        // fenêtre alignée sur les mots de la trame : huit pixels
        let (x0, y0) = (((b[0].floor() - 2.0).max(0.0) / 8.0).floor() * 8.0, (b[1].floor() - 2.0).max(0.0));
        let (x1, y1) = ((b[2].ceil() + 2.0).min(g.l as f64), (b[3].ceil() + 2.0).min(g.h as f64));
        if !(x1 - x0 >= 2.0 && y1 - y0 >= 2.0) || x1 - x0 > LM as f64 || y1 - y0 > HM as f64 {
            return Err(reprise);
        }
        let (h, l) = ((y1 - y0) as usize, (x1 - x0) as usize);
        let vue = Vue { rang: 4 * y0 as usize, mot: x0 as usize / 8, rangs: 4 * h, mots: (4 * l).div_ceil(32) };
        let mots = vue.mots;
        let (bloc, ds) = (vue.rangs * mots, r.decalages());
        let (fond, autres) = (self.trames.len(), self.trames.len() + ds.len() * bloc);
        let seul = image.signes.len() == 1;
        let autres = if seul { usize::MAX } else { autres };                    // aucun autre signe : le GPU n'a rien à lire
        self.trames.resize(fond + if seul { 1 } else { 2 } * ds.len() * bloc, 0);
        for (s, trames) in image.signes.iter().enumerate() {
            let but = if s == g.contours[k].signe { fond } else { autres };
            for (q, t) in trames.iter().enumerate() {
                for y in 0..vue.rangs {
                    let d = (vue.rang + y) * image.vue.mots + vue.mot;
                    for (a, b) in self.trames[but + q * bloc + y * mots..][..mots].iter_mut().zip(&t[d..]) {
                        *a |= b;
                    }
                }
            }
        }
        // l'arc à l'essai est retiré du fond : on y retrace ses courbes actuelles, telles que l'image les contient
        let actuel = &g.contours[k].noeuds;
        let n = actuel.len();
        let depart = if reprise.coupe && rangs[0] > reprise.courbe + 1 { rangs[0] - 1 } else { rangs[0] };
        for v in 0..courbes - reprise.coupe as usize {
            let (x, y) = (&actuel[(depart + v) % n], &actuel[(depart + v + 1) % n]);
            derouler(x, y, cordes(x, y), &mut pts);
            for (q, d) in ds.iter().enumerate() {
                for w in pts.windows(2) {
                    arete(&mut self.trames[fond + q * bloc..fond + (q + 1) * bloc], &vue, w[0], w[1], *d);
                }
            }
        }
        let cible = self.cibles.len();
        for y in y0 as usize..y1 as usize {
            for x in x0 as usize..x1 as usize {
                let i = y * g.l + x;
                self.cibles.push(if g.domaine[i] != 0 { g.cible[i] } else { ILLISIBLE });
            }
        }
        let mut e = Entree {
            n: [[0.0; 6]; NN], vif: [0; NN], mobile: [0; NN], nn: rangs.len() as i32, ferme: ferme as i32, sens: g.contours[k].sens as f32,
            h: h as i32, l: l as i32, mots: mots as i32, fond: fond as i32, autres: if seul { -1 } else { autres as i32 }, cible: cible as i32,
        };
        for (i, &v) in rangs.iter().enumerate() {
            let q = &liste[v];
            e.n[i] = [(q.x - x0) as f32, (q.y - y0) as f32, q.so as f32, q.en as f32, q.av as f32, q.ar as f32];
            e.vif[i] = q.vif as i32;
            e.mobile[i] = mobile[i] as i32;
        }
        reprise.rangs = rangs;
        reprise.origine = [x0, y0];
        self.entrees.push(e);
        self.reprises.push(reprise);
        Ok(())
    }

    fn vider(&mut self) {
        self.entrees.clear();
        self.reprises.clear();
        self.trames.clear();
        self.cibles.clear();
    }

    /// Ajoute le contenu de `autre`, dont les reprises sont déplacées.
    fn reunir(&mut self, autre: &mut Lot) {
        let (t, c) = (self.trames.len() as i32, self.cibles.len() as i32);
        self.entrees.extend(autre.entrees.iter().map(|&e| Entree { fond: e.fond + t, autres: if e.autres < 0 { -1 } else { e.autres + t }, cible: e.cible + c, ..e }));
        self.reprises.append(&mut autre.reprises);
        self.trames.extend_from_slice(&autre.trames);
        self.cibles.extend_from_slice(&autre.cibles);
    }
}

/// Une courbe coupée au paramètre donné (ou l'angle d'une courbe déjà courte) : noeuds du contour, centre de la reprise.
fn modifier(noeuds: &[Noeud], i: usize, lieu: f64) -> Option<(Vec<Noeud>, usize, bool)> {
    let mut neufs = noeuds.to_vec();
    let j = (i + 1) % neufs.len();
    if etendue(&neufs[i], &neufs[j]) >= COURT {
        let (a, m, b) = couper(&neufs[i], &neufs[j], lieu.clamp(0.3, 0.7));
        neufs[i] = a;
        neufs[j] = if i == j { Noeud { av: a.av, ..b } } else { b };
        neufs.insert(i + 1, m);
        return Some((neufs, i + 1, true));
    }
    let c = if lieu < 0.5 { i } else { j };
    if neufs[c].vif {
        return None;
    }
    neufs[c].vif = true;
    Some((neufs, c, false))
}

impl Suivi {
    fn accepter(&mut self, p: &Reprise, sortie: Vec<Noeud>, r: &Reglages) {
        let vieux = std::mem::replace(&mut self.groupe.contours[p.contour].noeuds, sortie);
        if let Some((image, _)) = &mut self.image {
            let c = &self.groupe.contours[p.contour];
            image.remplacer(&self.groupe, c.signe, &vieux, &c.noeuds, &r.decalages());
        }
        self.a_noter = true;
        self.change[p.contour] = true;
        if p.coupe {
            self.essais[p.contour].insert(p.courbe + 1, 0);
        }
    }

    /// Même reprise par le processeur, pour un arc trop grand ; vrai si elle est gardée. Le contour doit être celui d'où vient la reprise.
    fn sur_processeur(&mut self, p: &Reprise, r: &Reglages) -> bool {
        let gagne = self.groupe.sur_place(p.contour, &p.noeuds, p.centre, r).filter(|(_, [avant, v0, apres, v1])| {
            let exige = if p.libre { 1e-3 } else if *avant >= LOURD { 0.0 } else { r.gain };
            apres + v1 <= avant + v0 - exige
        });
        match gagne {
            Some((sortie, _)) => {
                self.accepter(p, sortie, r);
                return true;
            }
            None if !p.libre => self.essais[p.contour][p.courbe] += 1,
            None => {}
        }
        false
    }

    /// Refait l'image du groupe et ses désaccords s'ils ne sont plus à jour.
    fn regarder(&mut self, r: &Reglages) {
        if self.image.is_some() && !self.a_noter {
            return;
        }
        let (g, mut pts) = (&self.groupe, Vec::new());
        let image = self.image.take().map_or_else(|| Image::de(g, &r.decalages()), |(i, _)| i);
        let notes = g.contours.iter().map(|c| (0..c.noeuds.len()).map(|i| image.desaccord(g.l, &c.noeuds[i], &c.noeuds[(i + 1) % c.noeuds.len()], &mut pts)).collect()).collect();
        self.image = Some((image, notes));
        self.a_noter = false;
    }

    /// Reprises indépendantes de ce groupe. `phase` 0 à 2 : détente de tous les arcs, décalés d'un lot à l'autre ; 3 : coupe des courbes en désaccord.
    fn preparer(&mut self, lot: &mut Lot, g: usize, phase: usize, passe: usize, tout: bool, r: &Reglages) {
        let debut = lot.reprises.len();
        let mut grandes = Vec::new();
        if phase < 3 && !tout && !self.change.iter().any(|&c| c) {
            return;
        }
        self.regarder(r);
        let (image, notes) = self.image.as_ref().unwrap();
        for k in 0..notes.len() {
            let noeuds = &self.groupe.contours[k].noeuds;
            let n = noeuds.len();
            if phase < 3 {
                if !tout && !self.change[k] {
                    continue;
                }
                let pas = 2 * VOISINS + 2;
                let centres: Vec<usize> = if n <= 2 * VOISINS + 4 {
                    if phase == 0 { vec![0] } else { vec![] }
                } else {
                    (0..n / pas).map(|q| (q * pas + 2 * phase) % n).collect()
                };
                for c in centres {
                    // un arc dont tous les pixels sont justes n'a rien à y gagner
                    let faux: f64 = if n <= 2 * VOISINS + 4 { notes[k].iter().map(|x| x.0).sum() } else { (0..2 * VOISINS + 2).map(|q| notes[k][(c + n + q - VOISINS - 1) % n].0).sum() };
                    if faux < JUSTE {
                        continue;
                    }
                    let p = Reprise { groupe: g, contour: k, courbe: 0, centre: c, noeuds: noeuds.clone(), rangs: vec![], origine: [0.0; 2], coupe: false, libre: true };
                    if let Err(p) = lot.ajouter(&self.groupe, image, r, p) {
                        grandes.push(p);
                    }
                }
                continue;
            }
            let mut pris = vec![false; n];
            for i in (0..n).rev() {
                if notes[k][i].0 < r.exces || self.essais[k][i] > passe / 2 {
                    continue;
                }
                // noeuds mobiles de cette reprise, et leurs voisins, dans la numérotation d'avant la coupe
                let touche: Vec<usize> = if n <= 2 * VOISINS + 3 { (0..n).collect() } else { (0..2 * VOISINS + 4).map(|q| (i + n + q - VOISINS - 1) % n).collect() };
                if touche.iter().any(|&v| pris[v]) {
                    continue;
                }
                let Some((neufs, centre, coupe)) = modifier(noeuds, i, notes[k][i].1) else {
                    self.essais[k][i] += 1;
                    continue;
                };
                touche.iter().for_each(|&v| pris[v] = true);
                let p = Reprise { groupe: g, contour: k, courbe: i, centre, noeuds: neufs, rangs: vec![], origine: [0.0; 2], coupe, libre: false };
                if let Err(p) = lot.ajouter(&self.groupe, image, r, p) {
                    grandes.push(p);
                }
            }
        }
        if phase == 2 {
            self.change.fill(false);
        }
        // Une détente ne change que les noeuds de son arc, loin des autres : elle peut se faire tout de suite. Une coupe renumérote le contour :
        // une seule, et seulement si le GPU n'en a aucune du même contour ; sinon elle attend le lot suivant.
        let mut faits = Vec::new();
        for mut p in grandes {
            if p.libre {
                p.noeuds = self.groupe.contours[p.contour].noeuds.clone();
            } else if faits.contains(&p.contour) || lot.reprises[debut..].iter().any(|q| q.contour == p.contour) {
                continue;
            }
            faits.push(p.contour);
            self.sur_processeur(&p, r);
        }
    }
}

impl Atelier {
    /// Prépare le lot suivant ; rend le nombre de reprises confiées au GPU.
    fn preparer(&mut self, phase: usize, passe: usize, tout: bool) -> usize {
        let prochain = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for mien in &self.miens {
                let (suivis, r, prochain) = (&self.suivis, &self.r, &prochain);
                s.spawn(move || {
                    let mut mien = mien.lock().unwrap();
                    mien.vider();
                    loop {
                        let g = prochain.fetch_add(1, Ordering::Relaxed);
                        let Some(suivi) = suivis.get(g) else { break };
                        suivi.lock().unwrap().preparer(&mut mien, g, phase, passe, tout, r);
                    }
                });
            }
        });
        self.lot.vider();
        for m in &self.miens {
            self.lot.reunir(&mut m.lock().unwrap());
        }
        self.lot.entrees.len()
    }

    /// Garde les reprises qui améliorent l'accord ; rend leur nombre.
    fn appliquer(&mut self, sorties: &[Sortie]) -> usize {
        let mut liste: Vec<(Reprise, &Sortie)> = self.lot.reprises.drain(..).zip(sorties).collect();
        // de la dernière courbe à la première : une coupe ne décale que la suite, déjà traitée
        liste.sort_by_key(|(p, _)| (p.groupe, p.contour, std::cmp::Reverse(p.courbe)));
        // un groupe de signes par fil : aucun ne touche à celui d'un autre
        let mut parts: Vec<Mutex<Vec<(Reprise, &Sortie)>>> = Vec::new();
        for e in liste {
            match parts.last_mut().map(|p| p.get_mut().unwrap()) {
                Some(p) if p[0].0.groupe == e.0.groupe => p.push(e),
                _ => parts.push(Mutex::new(vec![e])),
            }
        }
        let (prochain, total) = (AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|s| {
            for _ in 0..self.miens.len() {
                s.spawn(|| {
                    while let Some(p) = parts.get(prochain.fetch_add(1, Ordering::Relaxed)) {
                        total.fetch_add(self.appliquer_groupe(std::mem::take(&mut p.lock().unwrap())), Ordering::Relaxed);
                    }
                });
            }
        });
        total.into_inner()
    }

    /// Reprises d'un même groupe, contour par contour, de la dernière courbe à la première.
    fn appliquer_groupe(&self, liste: Vec<(Reprise, &Sortie)>) -> usize {
        let (mut gardes, mut ici) = (0, (usize::MAX, 0));
        let (mut coupes, mut intact): (Vec<usize>, bool) = (Vec::new(), true);      // courbes coupées de ce contour depuis le début du lot ; rien n'y a encore changé
        for (p, s) in liste {
            if ici != (p.groupe, p.contour) {
                (ici, intact) = ((p.groupe, p.contour), true);
                coupes.clear();
            }
            let suivi = &mut *self.suivis[p.groupe].lock().unwrap();
            if s.etat != 0 {
                if intact && suivi.sur_processeur(&p, &self.r) {
                    (gardes, intact) = (gardes + 1, false);
                    coupes.extend(p.coupe.then_some(p.courbe));
                }
                continue;                                   // sinon, elle reviendra au prochain lot
            }
            let gagne = if p.libre {
                s.cout_apres < s.cout_avant - 1e-3
            } else {
                let exige = if s.avant as f64 >= LOURD { 0.0 } else { self.r.gain };
                (s.apres + s.virage_apres) as f64 <= (s.avant + s.virage_avant) as f64 - exige
            };
            if !gagne {
                if !p.libre {
                    suivi.essais[p.contour][p.courbe] += 1;
                }
                continue;
            }
            // le contour a pu changer ailleurs pendant ce lot : on n'y remplace que les noeuds mobiles de cet arc
            let mut neufs = suivi.groupe.contours[p.contour].noeuds.clone();
            if p.coupe {
                neufs.insert(p.courbe + 1, p.noeuds[p.centre]);
                coupes.push(p.courbe);
            }
            for (i, &v) in p.rangs.iter().enumerate().filter(|(i, _)| mobile(p.rangs.len(), *i)) {
                let rang = if p.coupe && v == p.courbe + 1 {
                    v
                } else {
                    let origine = if p.coupe && v > p.courbe + 1 { v - 1 } else { v };          // rang au début du lot
                    origine + coupes.iter().filter(|&&c| c < origine).count()
                };
                let q = s.n[i];
                neufs[rang] = Noeud { x: q[0] as f64 + p.origine[0], y: q[1] as f64 + p.origine[1], so: q[2] as f64, en: q[3] as f64, av: q[4] as f64, ar: q[5] as f64, vif: p.noeuds[v].vif };
            }
            suivi.accepter(&p, neufs, &self.r);
            (gardes, intact) = (gardes + 1, false);
        }
        gardes
    }
}

/// Le noeud i d'un arc de n noeuds bouge-t-il ?
fn mobile(n: usize, i: usize) -> bool {
    n < NN || (2..=2 * VOISINS + 2).contains(&i)
}

/// # Safety
/// Mêmes tableaux que `rapide_ajuster` ; `cible` et `domaine` doivent rester en place jusqu'à `gpu_fermer`.
#[no_mangle]
pub unsafe extern "C" fn gpu_ouvrir(groupes: i64, tailles: *const i64, pixels: *const i64, cible: *const u8, domaine: *const u8, bornes_contours: *const i64,
                                    bornes_noeuds: *const i64, infos: *const f64, noeuds: *const f64, reglages: *const f64, fils: i64) -> *mut Atelier {
    let ng = groupes as usize;
    let (tailles, pixels, bc) = (from_raw_parts(tailles, 2 * ng), from_raw_parts(pixels, ng + 1), from_raw_parts(bornes_contours, ng + 1));
    let nc = bc[ng] as usize;
    let bn = from_raw_parts(bornes_noeuds, nc + 1);
    let (infos, noeuds) = (from_raw_parts(infos, 2 * nc), from_raw_parts(noeuds, 7 * bn[nc] as usize));
    let v = from_raw_parts(reglages, 9);
    let r = Reglages { souple: v[0], exces: v[1], gain: v[2], passes: v[3] as usize, tours: v[4] as usize, tours_locaux: v[5] as usize, alleger: false, marge: v[7], virage: v[8] };
    let suivis = (0..ng).map(|g| {
        let (a, t) = (pixels[g] as usize, (pixels[g + 1] - pixels[g]) as usize);
        let contours: Vec<Contour> = (bc[g] as usize..bc[g + 1] as usize).map(|c| Contour {
            signe: infos[2 * c] as usize, sens: infos[2 * c + 1],
            noeuds: noeuds[7 * bn[c] as usize..7 * bn[c + 1] as usize].chunks(7).map(|n| Noeud { x: n[0], y: n[1], so: n[2], en: n[3], av: n[4], ar: n[5], vif: n[6] != 0.0 }).collect(),
        }).collect();
        Mutex::new(Suivi {
            essais: contours.iter().map(|c| vec![0; c.noeuds.len()]).collect(), image: None, a_noter: true, change: vec![true; contours.len()],
            groupe: Groupe { h: tailles[2 * g] as usize, l: tailles[2 * g + 1] as usize, cible: from_raw_parts(cible.add(a), t), domaine: from_raw_parts(domaine.add(a), t), contours },
        })
    }).collect();
    Box::into_raw(Box::new(Atelier { suivis, r, miens: (0..fils.max(1)).map(|_| Mutex::default()).collect(), lot: Lot::default() }))
}

/// # Safety
/// `a` vient de `gpu_ouvrir` ; `ou` reçoit les adresses des entrées, des trames et des cibles, `combien` leurs tailles.
#[no_mangle]
pub unsafe extern "C" fn gpu_preparer(a: *mut Atelier, phase: i64, passe: i64, tout: i64, ou: *mut *const u8, combien: *mut u64) -> i64 {
    let a = &mut *a;
    let n = a.preparer(phase as usize, passe as usize, tout != 0);
    for (i, (p, t)) in [(a.lot.entrees.as_ptr() as *const u8, n), (a.lot.trames.as_ptr() as *const u8, a.lot.trames.len()), (a.lot.cibles.as_ptr(), a.lot.cibles.len())].into_iter().enumerate() {
        *ou.add(i) = p;
        *combien.add(i) = t as u64;
    }
    n as i64
}

/// # Safety
/// `sorties` : autant de résultats que d'entrées du dernier lot.
#[no_mangle]
pub unsafe extern "C" fn gpu_appliquer(a: *mut Atelier, sorties: *const Sortie, n: i64) -> i64 {
    (*a).appliquer(from_raw_parts(sorties, n as usize)) as i64
}

#[no_mangle]
pub extern "C" fn gpu_structures(entree: &mut i64, sortie: &mut i64) {
    *entree = std::mem::size_of::<Entree>() as i64;
    *sortie = std::mem::size_of::<Sortie>() as i64;
}

/// # Safety
/// `a` vient de `gpu_ouvrir`.
#[no_mangle]
pub unsafe extern "C" fn gpu_noeuds(a: *const Atelier) -> i64 {
    (*a).suivis.iter().map(|s| s.lock().unwrap().groupe.contours.iter().map(|c| c.noeuds.len()).sum::<usize>()).sum::<usize>() as i64
}

/// # Safety
/// Tableaux de 7 x noeuds, contours + 1 et pixels valeurs ; `a` est rendu et ne doit plus servir.
#[no_mangle]
pub unsafe extern "C" fn gpu_fermer(a: *mut Atelier, noeuds: *mut f64, debuts: *mut i64, ecarts: *mut i8) {
    let a = Box::from_raw(a);
    let (mut n, mut c, mut e) = (0, 0, 0);
    *debuts = 0;
    for s in &a.suivis {
        let s = s.lock().unwrap();
        for q in &s.groupe.contours {
            for v in &q.noeuds {
                for (i, x) in [v.x, v.y, v.so, v.en, v.av, v.ar, v.vif as u8 as f64].into_iter().enumerate() {
                    *noeuds.add(7 * n + i) = x;
                }
                n += 1;
            }
            c += 1;
            *debuts.add(c) = n as i64;
        }
        for x in s.groupe.ecarts() {
            *ecarts.add(e) = x;
            e += 1;
        }
    }
}

/// Témoin : les mêmes reprises que le dernier lot, faites par le processeur ; 4 valeurs par reprise (écart et virages, avant et après).
///
/// # Safety
/// `valeurs` : 4 cases par entrée du dernier lot.
#[no_mangle]
pub unsafe extern "C" fn gpu_temoin(a: *const Atelier, valeurs: *mut f64) {
    let a = &*a;
    for (i, p) in a.lot.reprises.iter().enumerate() {
        let r = a.suivis[p.groupe].lock().unwrap().groupe.sur_place(p.contour, &p.noeuds, p.centre, &a.r).map_or([-1.0; 4], |(_, v)| v);
        for (k, v) in r.into_iter().enumerate() {
            *valeurs.add(4 * i + k) = v;
        }
    }
}

/// Somme des carrés d'écart de tous les groupes, en l'état.
///
/// # Safety
/// `a` vient de `gpu_ouvrir`.
#[no_mangle]
pub unsafe extern "C" fn gpu_total(a: *const Atelier) -> f64 {
    (*a).suivis.iter().map(|s| s.lock().unwrap().groupe.ecarts().iter().map(|&e| (e as f64).powi(2)).sum::<f64>()).sum()
}

/// Coupe d'un coup toutes les courbes dont le désaccord dépasse `seuil`, sans changer de tracé : les détentes qui suivent en tirent parti. Rend leur nombre.
///
/// # Safety
/// `a` vient de `gpu_ouvrir`.
#[no_mangle]
pub unsafe extern "C" fn gpu_couper(a: *mut Atelier, seuil: f64) -> i64 {
    let a = &*a;
    let (prochain, total) = (AtomicUsize::new(0), AtomicUsize::new(0));
    std::thread::scope(|s| {
        for _ in 0..a.miens.len() {
            s.spawn(|| {
                while let Some(suivi) = a.suivis.get(prochain.fetch_add(1, Ordering::Relaxed)) {
                    let suivi = &mut *suivi.lock().unwrap();
                    suivi.regarder(&a.r);
                    let notes = suivi.image.as_ref().unwrap().1.clone();
                    for (k, notes) in notes.iter().enumerate() {
                        for i in (0..notes.len()).rev().filter(|&i| notes[i].0 >= seuil) {
                            let noeuds = &suivi.groupe.contours[k].noeuds;
                            if etendue(&noeuds[i], &noeuds[(i + 1) % noeuds.len()]) < 2.0 * COURT {
                                continue;
                            }
                            if let Some((neufs, _, true)) = modifier(noeuds, i, notes[i].1) {
                                suivi.groupe.contours[k].noeuds = neufs;
                                suivi.essais[k].insert(i + 1, 0);
                                suivi.change[k] = true;
                                suivi.image = None;         // même tracé, mais ses cordes ne tombent plus aux mêmes points
                                total.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
            });
        }
    });
    total.into_inner() as i64
}
