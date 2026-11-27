"""Дисковый кэш чисел (радиальные интегралы, скорости ионизации) в файлах .npz.

Файл хранит массив ключей [m, k] (float64) и значений [m]. Значения не пересчитываются
и не округляются: из кэша возвращается ровно то число, которое было посчитано.

Папка: переменная окружения RYDBERG_CACHE_DIR, иначе results/ проекта (если есть),
иначе ~/.cache/rydberg. Удалить кэш = удалить файлы results/cache_*.npz.

Радиальные интегралы: rydberg.radial (водород) и rydberg.alkali (Rb) смотрят в кэш,
включённый через use_radial_cache(atom=...); ключ — упорядоченная пара уровней
(n1, l1, n2, l2, h) или (n1, l1, j1, n2, l2, j2, модель, h).
"""
import os
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from . import radial


def cache_dir():
    env = os.environ.get("RYDBERG_CACHE_DIR")
    if env:
        return Path(env)
    project_results = Path(__file__).resolve().parents[2] / "results"
    if project_results.is_dir():
        return project_results
    return Path.home() / ".cache" / "rydberg"


class DiskCache:
    """Словарь tuple(float) -> float, который читается из .npz и сохраняется обратно."""

    def __init__(self, path):
        self.path = Path(path)
        self.data = {}
        self._dirty = False
        if self.path.exists():
            with np.load(self.path) as z:
                self.data = dict(zip(map(tuple, z["keys"].tolist()), z["values"].tolist()))

    @staticmethod
    def _key(key):
        return tuple(float(k) for k in key)

    def get(self, key):
        return self.data.get(self._key(key))

    def __contains__(self, key):
        return self._key(key) in self.data

    def __setitem__(self, key, value):
        self.data[self._key(key)] = float(value)
        self._dirty = True

    def __len__(self):
        return len(self.data)

    def save(self):
        """Атомарная запись: сначала во временный файл, потом переименование."""
        if not self._dirty or not self.data:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(self.data.keys()), dtype=float)
        values = np.array(list(self.data.values()), dtype=float)
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez(tmp, keys=keys, values=values)
        os.replace(tmp, self.path)
        self._dirty = False


@contextmanager
def use_radial_cache(path=None, atom="H"):
    """Внутри блока радиальные интегралы берутся/кладутся в дисковый кэш;
    при выходе кэш сохраняется. atom="H" — rydberg.radial (cache_radial.npz),
    atom="Rb" — rydberg.alkali (cache_radial_Rb.npz). Вложенные вызовы используют
    внешний кэш."""
    if atom == "H":
        module, default = radial, "cache_radial.npz"
    elif atom == "Rb":
        from . import alkali
        module, default = alkali, "cache_radial_Rb.npz"
    else:
        raise ValueError("atom: 'H' или 'Rb'")
    if module._DISK_CACHE is not None:
        yield module._DISK_CACHE
        return
    store = DiskCache(path or cache_dir() / default)
    module._DISK_CACHE = store
    try:
        yield store
    finally:
        module._DISK_CACHE = None
        store.save()
