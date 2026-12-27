//! Ajustement des signes d'une page, groupe par groupe, sur plusieurs fils. Appelé depuis Python (outils/noeuds.py) par une interface C.

pub mod courbe;
pub mod descente;
pub mod epine;
pub mod groupe;
pub mod trame;

use courbe::Noeud;
use groupe::{Contour, Groupe, Reglages};
use std::slice::from_raw_parts;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Traite chaque groupe et rend ses (contours, écarts), dans l'ordre.
pub fn ajuster_tous(groupes: Vec<Groupe>, r: &Reglages, fils: usize) -> Vec<(Vec<Contour>, Vec<i8>)> {
    let mut ordre: Vec<usize> = (0..groupes.len()).collect();
    ordre.sort_by_key(|&i| std::cmp::Reverse(groupes[i].h * groupes[i].l));     // les plus longs d'abord
    let (lots, prochain) = (groupes.into_iter().map(|g| Mutex::new((g, Vec::new()))).collect::<Vec<_>>(), AtomicUsize::new(0));
    std::thread::scope(|s| {
        for _ in 0..fils.max(1) {
            s.spawn(|| {
                while let Some(&i) = ordre.get(prochain.fetch_add(1, Ordering::Relaxed)) {
                    let mut lot = lots[i].lock().unwrap();
                    lot.0.ajuster(r);
                    lot.1 = lot.0.ecarts();
                }
            });
        }
    });
    lots.into_iter().map(|m| m.into_inner().unwrap()).map(|(g, e)| (g.contours, e)).collect()
}

pub struct Resultat {
    noeuds: Vec<f64>,
    debuts: Vec<i64>,
    ecarts: Vec<i8>,
}

/// # Safety
/// Les tableaux doivent avoir les tailles annoncées : `tailles` 2 par groupe (h, l) ; `pixels` et `bornes_contours` groupes + 1 ;
/// `bornes_noeuds` contours + 1 ; `infos` 2 par contour (signe, sens) ; `noeuds` 7 par noeud ; `reglages` 9 valeurs.
#[no_mangle]
pub unsafe extern "C" fn rapide_ajuster(groupes: i64, tailles: *const i64, pixels: *const i64, cible: *const u8, domaine: *const u8, bornes_contours: *const i64,
                                        bornes_noeuds: *const i64, infos: *const f64, noeuds: *const f64, reglages: *const f64, fils: i64) -> *mut Resultat {
    let ng = groupes as usize;
    let (tailles, pixels, bc) = (from_raw_parts(tailles, 2 * ng), from_raw_parts(pixels, ng + 1), from_raw_parts(bornes_contours, ng + 1));
    let nc = bc[ng] as usize;
    let bn = from_raw_parts(bornes_noeuds, nc + 1);
    let (infos, noeuds) = (from_raw_parts(infos, 2 * nc), from_raw_parts(noeuds, 7 * bn[nc] as usize));
    let (cible, domaine) = (from_raw_parts(cible, pixels[ng] as usize), from_raw_parts(domaine, pixels[ng] as usize));
    let v = from_raw_parts(reglages, 9);
    let r = Reglages { souple: v[0], exces: v[1], gain: v[2], passes: v[3] as usize, tours: v[4] as usize, tours_locaux: v[5] as usize, alleger: v[6] != 0.0, marge: v[7], virage: v[8] };
    let calcul = || {
        let liste = (0..ng).map(|g| {
            let z = pixels[g] as usize..pixels[g + 1] as usize;
            Groupe {
                h: tailles[2 * g] as usize, l: tailles[2 * g + 1] as usize, cible: &cible[z.clone()], domaine: &domaine[z],
                contours: (bc[g] as usize..bc[g + 1] as usize).map(|c| Contour {
                    signe: infos[2 * c] as usize, sens: infos[2 * c + 1],
                    noeuds: noeuds[7 * bn[c] as usize..7 * bn[c + 1] as usize].chunks(7)
                        .map(|n| Noeud { x: n[0], y: n[1], so: n[2], en: n[3], av: n[4], ar: n[5], vif: n[6] != 0.0 }).collect(),
                }).collect(),
            }
        }).collect();
        let mut s = Resultat { noeuds: Vec::new(), debuts: vec![0], ecarts: Vec::new() };
        for (contours, ecarts) in ajuster_tous(liste, &r, fils as usize) {
            for c in contours {
                for n in &c.noeuds {
                    s.noeuds.extend([n.x, n.y, n.so, n.en, n.av, n.ar, n.vif as u8 as f64]);
                }
                s.debuts.push(s.noeuds.len() as i64 / 7);
            }
            s.ecarts.extend(ecarts);
        }
        s
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(calcul)) {
        Ok(s) => Box::into_raw(Box::new(s)),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `r` vient de `rapide_ajuster` et n'a pas été rendu.
#[no_mangle]
pub unsafe extern "C" fn rapide_noeuds(r: *const Resultat) -> i64 {
    ((*r).noeuds.len() / 7) as i64
}

/// # Safety
/// Tableaux de 7 x noeuds, contours + 1 et pixels valeurs ; `r` est rendu et ne doit plus servir.
#[no_mangle]
pub unsafe extern "C" fn rapide_copier(r: *mut Resultat, noeuds: *mut f64, debuts: *mut i64, ecarts: *mut i8) {
    let s = Box::from_raw(r);
    noeuds.copy_from_nonoverlapping(s.noeuds.as_ptr(), s.noeuds.len());
    debuts.copy_from_nonoverlapping(s.debuts.as_ptr(), s.debuts.len());
    ecarts.copy_from_nonoverlapping(s.ecarts.as_ptr(), s.ecarts.len());
}

#[cfg(test)]
mod essais {
    use super::*;
    use crate::courbe::*;
    use crate::trame::*;

    fn disque(cx: f64, cy: f64, r: f64) -> Vec<Noeud> {
        (0..4).map(|k| {
            let a = k as f64 * std::f64::consts::FRAC_PI_2;
            let t = a + std::f64::consts::FRAC_PI_2;
            Noeud { x: cx + r * a.cos(), y: cy + r * a.sin(), so: t, en: t, av: 0.5523 * r, ar: 0.5523 * r, vif: false }
        }).collect()
    }

    fn comptes(contours: &[Vec<Noeud>], h: usize, l: usize) -> Vec<u8> {
        let f = Fenetre { x0: 0.0, y0: 0.0, h, l };
        let (mut t, mut p) = (Trame::vide(&f), Vec::new());
        for c in contours {
            for v in 0..c.len() {
                let (a, b) = (&c[v], &c[(v + 1) % c.len()]);
                derouler(a, b, cordes(a, b), &mut p);
                t.suite(&f, &p);
            }
        }
        (0..h * l).map(|i| t.compte(i % l, i / l) as u8).collect()
    }

    const R: Reglages = Reglages { souple: 0.3, exces: 1.0, gain: 1.0, passes: 6, tours: 14, tours_locaux: 10, alleger: false, marge: 0.02, virage: 5.0 };

    #[test]
    fn un_carre_aligne_remplit_exactement_ses_pixels() {
        let f = Fenetre { x0: 0.0, y0: 0.0, h: 6, l: 70 };
        let mut t = Trame::vide(&f);
        t.suite(&f, &[[1.0, 1.0], [68.5, 1.0], [68.5, 4.0], [1.0, 4.0], [1.0, 1.0]]);
        assert_eq!((t.compte(0, 2), t.compte(1, 1), t.compte(67, 3), t.compte(68, 2), t.compte(69, 2), t.compte(5, 4)), (0, 16, 16, 8, 0, 0));
    }

    #[test]
    fn couper_ne_change_pas_le_trace() {
        let c = disque(10.0, 10.0, 7.0);
        let (a, m, b) = couper(&c[0], &c[1], 0.37);
        let mut p = Vec::new();
        derouler(&c[0], &c[1], 1000, &mut p);
        derouler(&a, &m, 100, &mut Vec::new());
        assert!((m.x - p[370][0]).hypot(m.y - p[370][1]) < 1e-9);
        assert!((a.so - c[0].so).abs() < 1e-12 && (b.en - c[1].en).abs() < 1e-12);
    }

    #[test]
    fn un_disque_deplace_retrouve_ses_comptes() {
        let vrai = vec![disque(15.3, 14.8, 9.4), disque(15.0, 15.0, 3.6).into_iter().rev().map(|n| Noeud { so: n.so + std::f64::consts::PI, en: n.en + std::f64::consts::PI, ..n }).collect()];
        let cible = comptes(&vrai, 30, 30);
        let domaine = vec![1u8; 900];
        let depart = |c: &Vec<Noeud>| c.iter().map(|n| Noeud { x: n.x + 0.3, y: n.y - 0.25, ..*n }).collect::<Vec<_>>();
        let g = Groupe { h: 30, l: 30, cible: &cible, domaine: &domaine, contours: vrai.iter().map(|c| Contour { noeuds: depart(c), sens: 1.0, signe: 0 }).collect() };
        let (_, e) = &ajuster_tous(vec![g], &R, 2)[0];
        // un écart isolé d'un seizième est admis (il ne vaut pas un noeud de plus), jamais davantage
        let bord = cible.iter().filter(|&&x| x > 0 && x < 16).count();
        let faux = e.iter().filter(|&&x| x != 0).count();
        assert!(faux * 20 <= bord, "{faux} pixels faux sur {bord}");
        assert!(e.iter().all(|x| x.abs() <= 1));
    }

    #[test]
    fn une_epine_est_vue_et_un_angle_vif_admis() {
        use crate::descente::Arc;
        use crate::epine::epine;
        let droit = |p: &[[f64; 2]]| -> Arc {
            let n = p.len();
            let dir = |a: [f64; 2], b: [f64; 2]| (b[1] - a[1]).atan2(b[0] - a[0]);
            let noeuds = (0..n).map(|i| {
                let (g, d) = (p[(i + n - 1) % n], p[(i + 1) % n]);
                let l = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) / 3.0;
                Noeud { x: p[i][0], y: p[i][1], so: dir(p[i], d), en: dir(g, p[i]), av: l(p[i], d), ar: l(g, p[i]), vif: true }
            }).collect();
            Arc { noeuds, mobile: vec![true; n], ferme: true, sens: 1.0, signe: 0 }
        };
        assert!(epine(&droit(&[[0.0, 0.0], [9.0, 0.0], [9.0, 5.0], [0.0, 5.0]])).is_none());
        assert!(epine(&droit(&[[0.0, 0.0], [9.0, 2.5], [0.0, 5.0]])).is_none());
        assert!(epine(&droit(&[[0.0, 0.0], [4.0, 0.0], [4.1, -3.0], [4.2, 0.0], [9.0, 0.0], [9.0, 5.0], [0.0, 5.0]])).is_some());
        assert!(epine(&droit(&[[0.0, 0.0], [5.0, 0.0], [4.0, -1.0], [4.0, 1.5], [9.0, 5.0], [0.0, 5.0]])).is_some());
        // corne basse et large au bout d'un trait, puis bout de trait simple
        assert!(epine(&droit(&[[0.0, 0.0], [9.0, 0.0], [9.2, 0.7], [10.3, 1.2], [9.2, 1.5], [9.0, 2.2], [0.0, 2.2]])).is_some());
        assert!(epine(&droit(&[[0.0, 0.0], [9.0, 0.0], [9.4, 1.1], [9.0, 2.2], [0.0, 2.2]])).is_none());
    }

    #[test]
    fn un_pixel_hors_du_domaine_n_agit_pas() {
        let vrai = disque(12.0, 12.0, 6.0);
        let mut cible = comptes(&[vrai.clone()], 24, 24);
        let mut domaine = vec![1u8; 576];
        for y in 10..13 { for x in 17..20 { cible[y * 24 + x] = 16; domaine[y * 24 + x] = 0; } }
        let g = Groupe { h: 24, l: 24, cible: &cible, domaine: &domaine, contours: vec![Contour { noeuds: vrai, sens: 1.0, signe: 0 }] };
        let (c, _) = &ajuster_tous(vec![g], &R, 1)[0];
        assert!(c[0].noeuds.iter().all(|n| ((n.x - 12.0).hypot(n.y - 12.0) - 6.0).abs() < 0.3));
    }
}
