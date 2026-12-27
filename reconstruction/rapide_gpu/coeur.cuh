// Une reprise, pour une taille de tableaux donnée par les macros de noyau.cu : inclus deux fois, arcs courants puis grands arcs.
struct Essai {
    float px[PT], py[PT];
    int debut[NS + 1];
    uint32_t t[HM * 4 * MW];
    int16_t e[HM * LM], rang[HM * LM];
    float v[EM][8];
    uint8_t c[EM];
    int16_t lig[EM];
    float r[RM];
    int ne, nl;
    int base[NN], inc[NS][8], m;
    float val[RM];
    float qx[QM], qy[QM], a[QM];
    uint8_t qui[QM];
};

__device__ void derouler(Essai &s, const float n[NN][6], int nn, int ns) {
    for (int i = 0; i < ns; i++) {
        float x[4], y[4];
        cubique(n[i], n[(i + 1) % nn], x, y);
        int k = s.debut[i], nb = s.debut[i + 1] - k - 1;
        for (int j = 0; j <= nb; j++) {
            float t = (float)j / nb, u = 1 - t, p0 = u * u * u, p1 = 3 * t * u * u, p2 = 3 * t * t * u, p3 = t * t * t;
            s.px[k + j] = p0 * x[0] + p1 * x[1] + p2 * x[2] + p3 * x[3];
            s.py[k + j] = p0 * y[0] + p1 * y[1] + p2 * y[2] + p3 * y[3];
        }
    }
}

// Somme des écarts (cible - rendu) par pixel sur les décalages ; rend la moyenne des sommes de carrés.
__device__ float ecarts(Essai &s, const Entree &q, int ns, const uint32_t *trames, const uint8_t *cibles, float marge) {
    int H = q.h * 4, L = q.l * 4, mots = q.mots, bloc = H * mots, nk = marge == 0 ? 1 : 4;
    const uint8_t *cible = cibles + q.cible;
    int somme = 0;
    for (int i = 0; i < q.h * q.l; i++) s.e[i] = 0;
    for (int k = 0; k < nk; k++) {
        float dx = marge * (k < 2 ? 1 : -1), dy = marge * (k % 2 ? -1 : 1);
        const uint32_t *fond = trames + q.fond + k * bloc, *autres = q.autres < 0 ? nullptr : trames + q.autres + k * bloc;
        for (int i = 0; i < bloc; i++) s.t[i] = fond[i];
        for (int i = 0; i < ns; i++)
            for (int j = s.debut[i]; j + 1 < s.debut[i + 1]; j++)
                arete(s.t, H, L, mots, (s.px[j] + dx) * 4 - .5f, (s.py[j] + dy) * 4 - .5f, (s.px[j + 1] + dx) * 4 - .5f, (s.py[j + 1] + dy) * 4 - .5f);
        for (int y = 0; y < q.h; y++)
            for (int w = 0; w < mots; w++) {
                uint32_t pair = 0, impair = 0;
                for (int r = 0; r < 4; r++) {
                    uint32_t v = s.t[(y * 4 + r) * mots + w];
                    if (autres) v |= autres[(y * 4 + r) * mots + w];
                    v = v - ((v >> 1) & 0x77777777u) - ((v >> 2) & 0x33333333u) - ((v >> 3) & 0x11111111u);
                    pair += v & 0x0F0F0F0Fu;
                    impair += (v >> 4) & 0x0F0F0F0Fu;
                }
                for (int z = 0; z < 8; z++) {
                    int x = w * 8 + z;
                    if (x >= q.l) break;
                    int voulu = cible[y * q.l + x];
                    if (voulu == 255) continue;
                    int d = voulu - (int)(((z & 1 ? impair : pair) >> (8 * (z >> 1))) & 0xFF);
                    if (d) { s.e[y * q.l + x] += d; somme += d * d; }
                }
            }
    }
    return (float)somme / nk;
}

__device__ bool effets_de(Essai &s, const Entree &q, const float n[NN][6], int ns, float part, const float tg[NS][4]) {
    s.ne = s.nl = 0;
    for (int i = 0; i < q.h * q.l; i++) s.rang[i] = -1;
    for (int i = 0; i < ns; i++) {
        const float *a = n[i], *b = n[(i + 1) % q.nn];
        int k = s.debut[i], nb = s.debut[i + 1] - k - 1, debut = s.ne;
        for (int j = 0; j < nb; j++) {
            float xa = s.px[k + j], ya = s.py[k + j], xb = s.px[k + j + 1], yb = s.py[k + j + 1];
            float nx = q.sens / 3 * (yb - ya), ny = -q.sens / 3 * (xb - xa);
            for (int z = 0; z < 3; z++) {
                float g = (z + .5f) / 3;
                int x = min(q.l - 1, max(0, (int)floorf(xa * (1 - g) + xb * g))), y = min(q.h - 1, max(0, (int)floorf(ya * (1 - g) + yb * g)));
                int p = y * q.l + x;
                if (s.rang[p] < 0) {
                    if (s.nl >= ED) return false;
                    s.rang[p] = s.nl;
                    s.r[s.nl++] = s.e[p] * part / 16;
                }
                if (s.ne == debut || s.lig[s.ne - 1] != s.rang[p]) {
                    if (s.ne >= ED) return false;
                    s.c[s.ne] = i; s.lig[s.ne] = s.rang[p];
                    for (int w = 0; w < 8; w++) s.v[s.ne][w] = 0;
                    s.ne++;
                }
                effet((j + g) / nb, nx, ny, a, b, tg[i], s.v[s.ne - 1]);
            }
        }
    }
    return true;
}

// Équations de régularité ; rend l'énergie, ou -1 si l'arc est trop long.
__device__ float regularite(Essai &s, const Entree &q, const float n[NN][6], int ns, float souple, const float tg[NS][4]) {
    if (souple == 0) return 0;
    float total = 0;
    for (int i = 0; i < ns; i++)
        for (int j = s.debut[i]; j + 1 < s.debut[i + 1]; j++) total += norme(s.px[j + 1] - s.px[j], s.py[j + 1] - s.py[j]);
    int voulu = max(8, (int)roundf(total / .8f));
    if (voulu > MR) return -1;
    float pas = total / voulu, parc = 0;
    int m = 0;
    float *Qx = s.qx, *Qy = s.qy, *T = s.a;           // tableaux des épines, libres à ce moment
    for (int i = 0; i < ns && m < voulu; i++) {
        int k = s.debut[i], nb = s.debut[i + 1] - k - 1;
        for (int j = 0; j < nb && m < voulu; j++) {
            float xa = s.px[k + j], ya = s.py[k + j], xb = s.px[k + j + 1], yb = s.py[k + j + 1], d = norme(xb - xa, yb - ya);
            while (m * pas < parc + d && m < voulu) {
                float f = fminf(1, fmaxf(0, (m * pas - parc) / d));
                Qx[m] = xa * (1 - f) + xb * f; Qy[m] = ya * (1 - f) + yb * f; T[m] = (j + f) / nb; s.qui[m] = i;
                m++;
            }
            parc += d;
        }
    }
    if (m < 5) return 0;
    const float coef[4] = {-1, 3, -3, 1};
    float energie = 0;
    for (int r = 0; r < (q.ferme ? m : m - 3); r++) {
        int w[4] = {r, (r + 1) % m, (r + 2) % m, (r + 3) % m};
        bool coupe = false;
        for (int z = 0; z < 3 && !coupe; z++) {
            int a = s.qui[w[z]], b = s.qui[w[z + 1]];
            if (w[z] + 1 >= m) b += ns;
            for (int v = a + 1; v <= b; v++) coupe |= q.vif[v % q.nn] != 0;
        }
        if (coupe) continue;
        float dx = 0, dy = 0;
        for (int z = 0; z < 4; z++) { dx += coef[z] * Qx[w[z]]; dy += coef[z] * Qy[w[z]]; }
        float tx = Qx[w[2]] - Qx[w[1]], ty = Qy[w[2]] - Qy[w[1]], g = fmaxf(norme(tx, ty), 1e-9f), nx = ty / g, ny = -tx / g;
        float pli = (dx * dx + dy * dy) / (.06f * .06f), p = souple / sqrtf(1 + pli);
        energie += souple * souple * .06f * .06f * log1pf(pli);
        s.r[s.nl] = -p * (nx * dx + ny * dy);
        for (int z = 0; z < 4; z++) {
            int i = s.qui[w[z]];
            float *g8 = s.v[s.ne];
            for (int u = 0; u < 8; u++) g8[u] = 0;
            effet(T[w[z]], p * coef[z] * nx, p * coef[z] * ny, n[i], n[(i + 1) % q.nn], tg[i], g8);
            s.c[s.ne] = i; s.lig[s.ne] = s.nl;
            s.ne++;
        }
        s.nl++;
    }
    return energie;
}

// Moindres carrés amortis, par gradient conjugué préconditionné ; une inconnue figée porte le rang m, une case toujours nulle.
__device__ void resoudre(Essai &s, float retenue, float *x) {
    float d[PM], r[PM], hd[PM], am[PM], inv[PM];
    int m = s.m;
    for (int i = 0; i <= m; i++) r[i] = hd[i] = x[i] = 0;
    for (int a = 0; a < s.ne; a++) {
        const int *q = s.inc[s.c[a]];
        float e = s.r[s.lig[a]];
        for (int k = 0; k < 8; k++) { float v = s.v[a][k]; r[q[k]] += v * e; hd[q[k]] += v * v; }
    }
    r[m] = 0; d[m] = 0;
    float rz = 0;
    for (int i = 0; i < m; i++) { am[i] = retenue * hd[i] + 2e-3f; inv[i] = 1 / (hd[i] + am[i]); d[i] = r[i] * inv[i]; rz += r[i] * d[i]; }
    float but = 1e-3f * rz;
    for (int tour = 0; tour < 40 && rz > but && rz > 1e-12f; tour++) {
        for (int i = 0; i < s.nl; i++) s.val[i] = 0;
        for (int a = 0; a < s.ne; a++) {
            const int *q = s.inc[s.c[a]];
            float w = 0;
            for (int k = 0; k < 8; k++) w += s.v[a][k] * d[q[k]];
            s.val[s.lig[a]] += w;
        }
        for (int i = 0; i < m; i++) hd[i] = am[i] * d[i];
        for (int a = 0; a < s.ne; a++) {
            const int *q = s.inc[s.c[a]];
            float w = s.val[s.lig[a]];
            for (int k = 0; k < 8; k++) hd[q[k]] += s.v[a][k] * w;
        }
        float dh = 0;
        for (int i = 0; i < m; i++) dh += d[i] * hd[i];
        float pas = rz / dh, neuf = 0;
        for (int i = 0; i < m; i++) { x[i] += pas * d[i]; r[i] -= pas * hd[i]; neuf += r[i] * r[i] * inv[i]; }
        float b = neuf / rz;
        for (int i = 0; i < m; i++) d[i] = r[i] * inv[i] + b * d[i];
        rz = neuf;
    }
}

__device__ void mettre(const Entree &q, const Essai &s, float n[NN][6], const float vieux[NN][6], const float *d) {
    for (int i = 0; i < q.nn; i++) {
        if (!q.mobile[i]) continue;
        const float *v = d + s.base[i];
        float c = fmaxf(.3f, etendue(vieux[i], vieux[(i + 1) % q.nn])), p = fmaxf(.3f, etendue(vieux[(i + q.nn - 1) % q.nn], vieux[i]));
        float r = fmaxf(1, norme(v[0], v[1]) / .5f), t = borne(v[2], .35f);
        n[i][0] += v[0] / r; n[i][1] += v[1] / r;
        n[i][2] += t;
        n[i][3] += q.vif[i] ? borne(v[5], .35f) : t;
        n[i][4] = fminf(.8f * c, fmaxf(.06f * c, n[i][4] + borne(v[3], .25f * c)));
        n[i][5] = fminf(.8f * p, fmaxf(.06f * p, n[i][5] + borne(v[4], .25f * p)));
    }
}

// Courbes entre lesquelles se trouve une épine, une boucle ou un repli ; 0 : aucune, -1 : arc trop long.
__device__ int epine(Essai &s, const Entree &q, const float n[NN][6], int ns, int *va, int *vb) {
    const float PAS = .25f;
    int m = 0;
    float parc = 0, suivant = 0;
    for (int i = 0; i < ns; i++) {
        float x[4], y[4];
        cubique(n[i], n[(i + 1) % q.nn], x, y);
        int nb = cordes(n[i], n[(i + 1) % q.nn]);
        float xa = x[0], ya = y[0];
        for (int j = 1; j <= nb; j++) {
            float t = (float)j / nb, u = 1 - t, p0 = u * u * u, p1 = 3 * t * u * u, p2 = 3 * t * t * u, p3 = t * t * t;
            float xb = p0 * x[0] + p1 * x[1] + p2 * x[2] + p3 * x[3], yb = p0 * y[0] + p1 * y[1] + p2 * y[2] + p3 * y[3], d = norme(xb - xa, yb - ya);
            while (suivant < parc + d) {
                if (m >= QM) return -1;
                float f = (suivant - parc) / d;
                s.qx[m] = xa * (1 - f) + xb * f; s.qy[m] = ya * (1 - f) + yb * f; s.qui[m] = i;
                m++;
                suivant += PAS;
            }
            parc += d; xa = xb; ya = yb;
        }
    }
    if (q.ferme && m < 8) return 0;
    if (!q.ferme || parc > 8) {
        int pas = q.ferme ? m : m - 1, large = 12, dernier = q.ferme ? pas : pas - 1;
        if (dernier > large) {
            float avant = 0, premier = 0;
            for (int i = 0; i < pas; i++) {               // s.a[i] : virage entre les pas i et i + 1
                int j = i + 1 < m ? i + 1 : 0;
                float a = atan2f(s.qy[j] - s.qy[i], s.qx[j] - s.qx[i]);
                if (i) { float d = fabsf(a - avant); s.a[i - 1] = fminf(d, TAU - d); } else premier = a;
                avant = a;
            }
            float d = fabsf(premier - avant);
            s.a[pas - 1] = fminf(d, TAU - d);
            float total = 0;
            for (int i = 0; i < large; i++) total += s.a[i];
            for (int i = 0; i < (q.ferme ? dernier : dernier - large); i++) {
                if (total > 4.0f) { *va = s.qui[i]; *vb = s.qui[(i + large) % m]; return 1; }
                total += s.a[(i + large) % pas] - s.a[i];
            }
        }
    }
    int portee = min(56, q.ferme ? m / 2 : m);
    for (int i = 0; i < m; i++)
        for (int e = 3; e <= portee;) {
            int j = i + e;
            if (j >= m) { if (!q.ferme) break; j -= m; }
            float d = norme(s.qx[i] - s.qx[j], s.qy[i] - s.qy[j]), seuil = fminf(.15f, .18f * e * PAS);
            if (d < seuil) { *va = s.qui[i]; *vb = s.qui[j]; return 1; }
            e += max(1, (int)((d - seuil) / PAS));
        }
    return 0;
}

__device__ bool refuser(Essai &s, const Entree &q, float n[NN][6], const float vieux[NN][6], int ns) {
    int a, b;
    for (int k = 0; k < 6; k++) {
        int r = epine(s, q, n, ns, &a, &b);
        if (r < 0) return false;
        if (!r) return true;
        int fin = (b < a ? b + ns : b) + 1;
        for (int v = a; v <= fin; v++) for (int z = 0; z < 6; z++) n[v % q.nn][z] = vieux[v % q.nn][z];
    }
    int r = epine(s, q, n, ns, &a, &b);
    if (r) for (int v = 0; v < q.nn; v++) for (int z = 0; z < 6; z++) n[v][z] = vieux[v][z];
    return r >= 0;
}

__device__ float virages(const Essai &s, const Entree &q, int ns) {
    float total = 0, premier = 0, dernier = 0;
    bool vu = false;
    for (int i = 0; i < ns; i++)
        for (int j = s.debut[i]; j + 1 < s.debut[i + 1]; j++) {
            float x = s.px[j + 1] - s.px[j], y = s.py[j + 1] - s.py[j];
            if (norme(x, y) < 1e-5f) continue;
            float a = atan2f(y, x);
            if (vu) { float d = fabsf(a - dernier); total += fminf(d, TAU - d); } else { premier = a; vu = true; }
            dernier = a;
        }
    if (q.ferme && vu) { float d = fabsf(premier - dernier); total += fminf(d, TAU - d); }
    return total;
}

__device__ void traiter(Essai &s, const Entree &q, Sortie &o, const uint32_t *trames, const uint8_t *cibles, Reglages r) {
    int ns = q.ferme ? q.nn : q.nn - 1;
    float n[NN][6], vieux[NN][6], d[PM + 6];
    for (int i = 0; i < q.nn; i++) for (int k = 0; k < 6; k++) n[i][k] = o.n[i][k] = q.n[i][k];
    o.etat = 1;
    if (q.h > HM || q.mots > MW) return;
    s.m = 0;
    for (int i = 0; i < q.nn; i++) { s.base[i] = s.m; if (q.mobile[i]) s.m += q.vif[i] ? 6 : 5; }
    s.debut[0] = 0;
    for (int i = 0; i < ns; i++) {
        int j = (i + 1) % q.nn, *z = s.inc[i];
        for (int k = 0; k < 8; k++) z[k] = s.m;
        if (q.mobile[i]) for (int k = 0; k < 4; k++) z[k] = s.base[i] + k;
        if (q.mobile[j]) { int c = s.base[j]; z[4] = c; z[5] = c + 1; z[6] = c + (q.vif[j] ? 5 : 2); z[7] = c + 4; }
        s.debut[i + 1] = s.debut[i] + cordes(n[i], n[j]) + 1;
        if (s.debut[i + 1] > PT) return;
    }
    float mieux = 1e30f, retenue = .05f, part = r.marge == 0 ? 1 : .25f;
    int sterile = 0;
    for (int t = 0; t <= r.tours; t++) {
        derouler(s, n, q.nn, ns);
        float somme = ecarts(s, q, ns, trames, cibles, r.marge), tg[NS][4];
        for (int i = 0; i < ns; i++) { const float *b = n[(i + 1) % q.nn]; tg[i][0] = cosf(n[i][2]); tg[i][1] = sinf(n[i][2]); tg[i][2] = cosf(b[3]); tg[i][3] = sinf(b[3]); }
        if (!effets_de(s, q, n, ns, part, tg)) return;
        float energie = regularite(s, q, n, ns, r.souple, tg);
        if (energie < 0) return;
        float tourne = r.virage * virages(s, q, ns), cout = somme + 256 * energie + tourne;
        if (!t) { o.avant = somme; o.virage_avant = tourne; o.cout_avant = cout; }
        if (cout < mieux) {
            sterile = cout < mieux - .5f ? 0 : sterile + 1;
            mieux = cout;
            o.apres = somme; o.virage_apres = tourne; o.cout_apres = cout;
            for (int i = 0; i < q.nn; i++) for (int k = 0; k < 6; k++) o.n[i][k] = n[i][k];
        } else {
            sterile++;
            retenue = fminf(retenue * 1.6f, 2);
        }
        if (t == r.tours || sterile > 3) break;
        resoudre(s, retenue, d);
        for (int i = 0; i < q.nn; i++) for (int k = 0; k < 6; k++) vieux[i][k] = n[i][k];
        mettre(q, s, n, vieux, d);
        if (!refuser(s, q, n, vieux, ns)) return;
    }
    o.etat = 0;
}

