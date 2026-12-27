//! Interdit les épines et les boucles : deux points d'un même contour, éloignés le long du trait, ne peuvent pas presque se toucher.
//!
//! Une épine plus mince que l'espace entre deux points d'échantillonnage ne change aucun compte : seule la géométrie peut la voir.

use crate::courbe::*;
use crate::descente::Arc;

const PAS: f64 = 0.25; // px entre deux points examinés
const PORTEE: f64 = 14.0; // px le long du trait
const ECART_MIN: f64 = 0.15; // px : aucun trait ni aucun creux du livre n'est si mince
const OUVERTURE: f64 = 0.18; // écart / distance le long du trait : angle d'au moins 20 degrés
const PROCHE: f64 = 0.6; // px le long du trait en deçà desquels rien n'est examiné

const FENETRE: f64 = 3.0; // px le long du trait
const VIRAGE_MAX: f64 = 4.0; // radians sur cette longueur : un bout de trait en tourne 3,1 ; une corne ou un repli, 4,5 et plus
const PETIT: f64 = 8.0; // px : le tour d'un très petit creux, lui, tourne vite partout

/// Courbes (première, dernière) entre lesquelles se trouve une épine ou une boucle.
pub fn epine(arc: &Arc) -> Option<(usize, usize)> {
    let (mut q, mut qui, mut pts) = (Vec::new(), Vec::new(), Vec::new());
    let (mut s, mut suivant) = (0.0, 0.0);
    for v in 0..arc.courbes() {
        let (a, b) = arc.bouts(v);
        derouler(a, b, cordes(a, b), &mut pts);
        for w in pts.windows(2) {
            let d = (w[1][0] - w[0][0]).norme(w[1][1] - w[0][1]);
            while suivant < s + d {
                let f = (suivant - s) / d;
                q.push([w[0][0] * (1.0 - f) + w[1][0] * f, w[0][1] * (1.0 - f) + w[1][1] * f]);
                qui.push(v);
                suivant += PAS;
            }
            s += d;
        }
    }
    let n = q.len();
    if arc.ferme && n < 8 {
        return None;
    }
    if !arc.ferme || s > PETIT {
        let pas = if arc.ferme { n } else { n.saturating_sub(1) };
        let dir: Vec<f64> = (0..pas).map(|i| { let (a, b) = (q[i], q[(i + 1) % n]); (b[1] - a[1]).atan2(b[0] - a[0]) }).collect();
        let tours: Vec<f64> = (0..pas).map(|i| { let d = (dir[if i + 1 < pas { i + 1 } else { 0 }] - dir[i]).abs(); d.min(std::f64::consts::TAU - d) }).collect();
        let tour = |i: usize| tours[i];
        let (large, dernier) = ((FENETRE / PAS) as usize, if arc.ferme { pas } else { pas.saturating_sub(1) });
        if dernier > large {
            let mut total: f64 = (0..large).map(tour).sum();
            for i in 0..if arc.ferme { dernier } else { dernier - large } {
                if total > VIRAGE_MAX {
                    return Some((qui[i], qui[(i + large) % n]));
                }
                total += tour((i + large) % pas) - tour(i);
            }
        }
    }
    let portee = ((PORTEE / PAS) as usize).min(if arc.ferme { n / 2 } else { n });
    let premier = (PROCHE / PAS).ceil() as usize;
    for i in 0..n {
        let mut e = premier;
        while e <= portee {
            let j = i + e;
            if j >= n && !arc.ferme {
                break;
            }
            let j = j % n;
            let d = (q[i][0] - q[j][0]).norme(q[i][1] - q[j][1]);
            let seuil = ECART_MIN.min(OUVERTURE * e as f64 * PAS);
            if d < seuil {
                return Some((qui[i], qui[j]));
            }
            e += (((d - seuil) / PAS) as usize).max(1); // le trait ne peut pas revenir plus vite que sa propre longueur
        }
    }
    None
}

/// Rend leurs anciennes valeurs aux noeuds voisins de chaque épine, puis à tout l'arc s'il en reste une.
pub fn refuser(arc: &mut Arc, avant: &[Noeud]) {
    let n = arc.noeuds.len();
    for _ in 0..6 {
        let Some((a, b)) = epine(arc) else { return };
        let dernier = if b < a { b + arc.courbes() } else { b } + 1;
        for v in a..=dernier {
            arc.noeuds[v % n] = avant[v % n];
        }
    }
    if epine(arc).is_some() {
        arc.noeuds.copy_from_slice(avant);
    }
}
