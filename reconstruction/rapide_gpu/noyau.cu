// Reprises locales d'arcs de courbe, une par fil du GPU. Portage fidèle de rapide/src/descente.rs et epine.rs, en simple précision, dans une fenêtre locale.
// Un essai qui ne tient pas dans les tableaux rend etat = 1 : il est alors repris par le processeur.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <vector>

#define NN 9          // noeuds d'un arc
#define NS 8          // courbes
#define CM 64         // cordes par courbe
#define TAU 6.28318530718f

struct Entree {
    float n[NN][6];                       // x, y (dans la fenêtre), sortant, entrant, après, avant
    int32_t vif[NN], mobile[NN];
    int32_t nn, ferme;
    float sens;
    int32_t h, l, mots;
    int32_t fond, autres, cible;          // rangs dans les tableaux communs ; fond et autres : un bloc par décalage
};
struct Sortie {
    float n[NN][6];
    float avant, virage_avant, cout_avant, apres, virage_apres, cout_apres;
    int32_t etat;
};
struct Reglages { float souple, virage, marge; int32_t tours; };

__device__ inline float norme(float x, float y) { return sqrtf(x * x + y * y); }
__device__ inline float borne(float v, float m) { return fminf(m, fmaxf(-m, v)); }

__device__ void cubique(const float *a, const float *b, float *cx, float *cy) {
    cx[0] = a[0]; cy[0] = a[1]; cx[3] = b[0]; cy[3] = b[1];
    cx[1] = a[0] + a[4] * cosf(a[2]); cy[1] = a[1] + a[4] * sinf(a[2]);
    cx[2] = b[0] - b[5] * cosf(b[3]); cy[2] = b[1] - b[5] * sinf(b[3]);
}

__device__ float etendue(const float *a, const float *b) {
    float x[4], y[4];
    cubique(a, b, x, y);
    return (a[4] + norme(x[2] - x[1], y[2] - y[1]) + b[5] + norme(a[0] - b[0], a[1] - b[1])) / 2;
}

__device__ int cordes(const float *a, const float *b) {
    float x[4], y[4];
    cubique(a, b, x, y);
    float d0 = norme(x[0] - 2 * x[1] + x[2], y[0] - 2 * y[1] + y[2]), d1 = norme(x[1] - 2 * x[2] + x[3], y[1] - 2 * y[2] + y[3]);
    float n = fmaxf(sqrtf(.75f * fmaxf(d0, d1) / .003f), etendue(a, b));
    return min(CM, max(3, (int)ceilf(n)));
}

__device__ void arete(uint32_t *t, int H, int L, int mots, float xa, float ya, float xb, float yb) {
    if (ya == yb) return;
    if (ya > yb) { float z = xa; xa = xb; xb = z; z = ya; ya = yb; yb = z; }
    int r0 = max(0, (int)ceilf(ya)), r1 = min(H, (int)ceilf(yb));
    if (r0 >= r1) return;
    float p = (xb - xa) / (yb - ya);
    for (int r = r0; r < r1; r++) {
        int c = max(0, (int)ceilf(xa + (r - ya) * p));
        if (c >= L) continue;
        uint32_t *g = t + r * mots;
        g[c >> 5] ^= 0xFFFFFFFFu << (c & 31);
        for (int w = (c >> 5) + 1; w < mots; w++) g[w] ^= 0xFFFFFFFFu;
    }
}

__device__ inline void effet(float t, float x, float y, const float *a, const float *b, const float *tg, float *g) {
    float u = 1 - t, p0 = u * u * u, p1 = 3 * t * u * u, p2 = 3 * t * t * u, p3 = t * t * t;
    g[0] += x * (p0 + p1); g[1] += y * (p0 + p1);
    g[2] += p1 * a[4] * (tg[0] * y - tg[1] * x); g[3] += p1 * (tg[0] * x + tg[1] * y);
    g[4] += x * (p2 + p3); g[5] += y * (p2 + p3);
    g[6] -= p2 * b[5] * (tg[2] * y - tg[3] * x); g[7] -= p2 * (tg[2] * x + tg[3] * y);
}

// Tableaux pour les arcs courants (mémoire propre à chaque fil), puis pour les grands (mémoire commune, moins de fils à la fois).
#define HM 64         // hauteur et largeur de fenêtre, px
#define LM 96
#define MW 12          // mots de 32 points par rangée
#define PT 440        // points déroulés d'un arc
#define ED 480        // effets sur les pixels
#define MR 170        // points de régularité
#define QM 600        // points examinés pour les épines
#define EM (ED + 4 * MR)
#define RM (ED + MR)
#define PM 55         // inconnues, plus une case toujours nulle
namespace courant {
#include "coeur.cuh"
enum { HAUTEUR = HM, MOTS = MW };
}
#undef HM
#undef LM
#undef MW
#undef PT
#undef ED
#undef MR
#undef QM
#define HM 120
#define LM 192
#define MW 24
#define PT 560
#define ED 1100
#define MR 420
#define QM 1400
namespace grand {
#include "coeur.cuh"
}

__global__ void noyau_courant(const Entree *q, Sortie *o, const int *ordre, int nb, const uint32_t *trames, const uint8_t *cibles, Reglages r) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb) return;
    courant::Essai s;                           // mémoire propre au fil
    courant::traiter(s, q[ordre[i]], o[ordre[i]], trames, cibles, r);
}

__global__ void noyau_grand(const Entree *q, Sortie *o, const int *lesquels, int nb, const uint32_t *trames, const uint8_t *cibles, Reglages r, grand::Essai *place) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nb) grand::traiter(place[i], q[lesquels[i]], o[lesquels[i]], trames, cibles, r);
}

struct Memoire { void *p = nullptr; size_t t = 0; };
static Memoire M[7];
static cudaStream_t file;
#define GRANDS 1536          // grands arcs calculés à la fois

static cudaError_t reserver(Memoire &m, size_t t) {
    if (m.t >= t) return cudaSuccess;
    if (m.p) cudaFree(m.p);
    m.t = t + t / 4 + 1024;
    return cudaMalloc(&m.p, m.t);
}

#define V(x) { cudaError_t z = x; if (z != cudaSuccess) { fprintf(stderr, "CUDA : %s\n", cudaGetErrorString(z)); return (int)z; } }

extern "C" __declspec(dllexport) int gpu_tailles(int *entree, int *sortie, int *h, int *l) { *entree = sizeof(Entree); *sortie = sizeof(Sortie); *h = 120; *l = 192; return NN; }

extern "C" __declspec(dllexport) int gpu_essais(const Entree *q, int nb, const uint32_t *trames, size_t nt, const uint8_t *cibles, size_t nc, const Reglages *r, Sortie *o) {
    static bool pret = false;
    if (!pret) { V(cudaSetDevice(0)); V(cudaDeviceSetLimit(cudaLimitStackSize, 112 * 1024)); V(cudaStreamCreate(&file)); pret = true; }
    V(reserver(M[0], nb * sizeof(Entree))); V(reserver(M[1], nb * sizeof(Sortie))); V(reserver(M[2], nt * 4)); V(reserver(M[3], nc));
    V(cudaMemcpy(M[0].p, q, nb * sizeof(Entree), cudaMemcpyHostToDevice)); V(cudaMemcpy(M[2].p, trames, nt * 4, cudaMemcpyHostToDevice));
    V(cudaMemcpy(M[3].p, cibles, nc, cudaMemcpyHostToDevice));
    const Entree *e = (const Entree *)M[0].p;
    Sortie *s = (Sortie *)M[1].p;
    // Essais de même ampleur côte à côte : les fils d'un même groupe avancent alors du même pas. Les grandes fenêtres vont au second noyau, en même temps.
    std::vector<int> petits, grands;
    for (int i = 0; i < nb; i++) (q[i].h > courant::HAUTEUR || q[i].mots > courant::MOTS ? grands : petits).push_back(i);
    auto ampleur = [&](int i) { return q[i].h * q[i].l; };
    std::sort(petits.begin(), petits.end(), [&](int i, int j) { return ampleur(i) > ampleur(j); });
    V(reserver(M[4], (nb + 1) * sizeof(int))); V(reserver(M[5], GRANDS * sizeof(grand::Essai))); V(reserver(M[6], (nb + 1) * sizeof(int)));
    V(cudaMemcpy(M[4].p, petits.data(), petits.size() * sizeof(int), cudaMemcpyHostToDevice));
    const uint32_t *tr = (const uint32_t *)M[2].p;
    const uint8_t *ci = (const uint8_t *)M[3].p;
    auto lancer_grands = [&]() -> cudaError_t {
        if (grands.empty()) return cudaSuccess;
        cudaError_t z = cudaMemcpy(M[6].p, grands.data(), grands.size() * sizeof(int), cudaMemcpyHostToDevice);
        for (int d = 0; d < (int)grands.size() && z == cudaSuccess; d += GRANDS) {
            int k = min(GRANDS, (int)grands.size() - d);
            noyau_grand<<<(k + 7) / 8, 8, 0, file>>>(e, s, (const int *)M[6].p + d, k, tr, ci, *r, (grand::Essai *)M[5].p);
            z = cudaGetLastError();
        }
        return z;
    };
    int bloc = petits.size() > 6000 ? 64 : petits.size() > 3000 ? 16 : 8;       // les fils d'un groupe s'attendent : peu à la fois tant que la carte a de la place
    if (!petits.empty()) noyau_courant<<<((int)petits.size() + bloc - 1) / bloc, bloc>>>(e, s, (const int *)M[4].p, (int)petits.size(), tr, ci, *r);
    V(cudaGetLastError());
    std::vector<char> deja(nb, 0);
    for (int i : grands) deja[i] = 1;
    V(lancer_grands());
    V(cudaDeviceSynchronize());
    V(cudaMemcpy(o, s, nb * sizeof(Sortie), cudaMemcpyDeviceToHost));
    grands.clear();                             // arcs sinueux qui n'ont pas tenu dans les tableaux courants
    for (int i = 0; i < nb; i++) if (o[i].etat && !deja[i]) grands.push_back(i);
    if (!grands.empty()) {
        V(lancer_grands()); V(cudaDeviceSynchronize());
        V(cudaMemcpy(o, s, nb * sizeof(Sortie), cudaMemcpyDeviceToHost));
    }
    return 0;
}
