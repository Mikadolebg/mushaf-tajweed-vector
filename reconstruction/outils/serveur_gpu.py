"""Un seul processus parle à la carte graphique ; les autres lui confient leurs signes et attendent.

Les demandes arrivées pendant un calcul sont traitées ensemble au suivant : plus il y a de pages à la fois, mieux la carte est employée."""
import os
import queue
import threading
from multiprocessing.connection import Client, Listener
import numpy as np
import rapide_gpu

VARIABLE = "RAPIDE_SERVEUR"         # adresse du serveur, transmise aux processus fils par l'environnement
ENSEMBLE = 12                       # demandes traitées à la fois, au plus
PATIENCE = 1.5                      # s : attente d'une demande de plus, quand la carte est libre
CLE = b"mushaf"


class Serveur:
    """`with Serveur():` autour du lancement des processus qui calculent des pages."""

    def __init__(self, fils=3):
        self._fils, self._demandes, self._fin = fils, queue.Queue(), False
        self.pages = self.lots = 0

    def __enter__(self):
        self._ecoute = Listener(None, authkey=CLE)
        os.environ[VARIABLE] = self._ecoute.address
        for tache in (self._accueillir, self._calculer):
            threading.Thread(target=tache, daemon=True).start()
        return self

    def __exit__(self, *_):
        self._fin = True
        os.environ.pop(VARIABLE, None)
        self._ecoute.close()

    def _accueillir(self):
        while not self._fin:
            try:
                c = self._ecoute.accept()
            except OSError:
                if self._fin:
                    return
                continue
            threading.Thread(target=self._recevoir, args=(c,), daemon=True).start()

    def _recevoir(self, c):
        try:
            self._demandes.put((c, *c.recv()))
        except (EOFError, OSError):         # processus interrompu avant d'avoir tout dit
            c.close()

    def _calculer(self):
        while not self._fin:
            lot = [self._demandes.get()]
            while len(lot) < ENSEMBLE:
                try:
                    lot.append(self._demandes.get(timeout=PATIENCE))
                except queue.Empty:
                    break
            for reglages in {d[2] for d in lot}:
                self._traiter([d for d in lot if d[2] == reglages], reglages)

    def _traiter(self, lot, reglages):
        try:
            rendus = rapide_gpu.ajuster_groupes([g for _, groupes, _ in lot for g in groupes], reglages, self._fils)
            reponses, debut = [], 0
            for _, groupes, _ in lot:
                reponses.append(rendus[debut:debut + len(groupes)])
                debut += len(groupes)
        except Exception as e:              # noqa: BLE001  l'erreur est rendue à chaque demandeur, qui la signale
            reponses = [e] * len(lot)
        self.pages, self.lots = self.pages + len(lot), self.lots + 1
        for (c, _, _), r in zip(lot, reponses):
            try:
                c.send(r)
            except OSError:
                pass
            c.close()


def demander(groupes, reglages):
    """Côté page : confie des groupes de signes au serveur et rend leur résultat."""
    with Client(os.environ[VARIABLE], authkey=CLE) as c:
        c.send(([(np.asarray(q, np.uint8), np.asarray(d, bool), contours) for q, d, contours in groupes], tuple(reglages)))
        r = c.recv()
    if isinstance(r, Exception):
        raise r
    return r
