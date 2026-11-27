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
