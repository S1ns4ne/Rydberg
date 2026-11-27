"""Дисковый кэш радиальных интегралов: те же числа, файл переживает перезапуск."""
from rydberg import radial
from rydberg.cache import DiskCache, use_radial_cache


def test_radial_cache_roundtrip(tmp_path):
    path = tmp_path / "cache_radial.npz"
    radial._radial_cached.cache_clear()
    ref = radial.radial_integral(12, 3, 9, 2)
    radial._radial_cached.cache_clear()
    with use_radial_cache(path) as store:
        assert radial.radial_integral(12, 3, 9, 2) == ref
        assert (9, 2, 12, 3, radial.H_DEFAULT) in store         # пара упорядочена
    assert path.exists() and len(DiskCache(path)) == 1
    assert radial._DISK_CACHE is None


def test_radial_cache_is_used(tmp_path):
    # значение из файла возвращается без пересчёта (подменим его, чтобы это увидеть)
    path = tmp_path / "cache_radial.npz"
    store = DiskCache(path)
    store[(4, 0, 5, 1, radial.H_DEFAULT)] = 123.0
    store.save()
    radial._radial_cached.cache_clear()
    with use_radial_cache(path):
        assert radial.radial_integral(5, 1, 4, 0) == 123.0
    radial._radial_cached.cache_clear()
    assert radial.radial_integral(5, 1, 4, 0) != 123.0          # без кэша — честный расчёт


def test_alkali_radial_cache(tmp_path):
    # Rb: тот же механизм, отдельный файл, ключ включает j и модель
    from rydberg import alkali
    path = tmp_path / "cache_radial_Rb.npz"
    alkali._radial.cache_clear()
    ref = alkali.radial_integral(12, 0, 1, 9, 1, 3, kind="coulomb")
    alkali._radial.cache_clear()
    with use_radial_cache(path, atom="Rb") as store:
        assert alkali.radial_integral(12, 0, 1, 9, 1, 3, kind="coulomb") == ref
        assert len(store) == 1
    assert alkali._DISK_CACHE is None
    store = DiskCache(path)
    key = next(iter(store.data))
    store[key] = 7.0
    store.save()
    alkali._radial.cache_clear()
    with use_radial_cache(path, atom="Rb"):
        assert alkali.radial_integral(9, 1, 3, 12, 0, 1, kind="coulomb") == 7.0
        assert alkali.radial_integral(9, 1, 3, 12, 0, 1, kind="model") != 7.0
    alkali._radial.cache_clear()
