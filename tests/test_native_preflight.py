"""Linux reference CI compiles a model-free native ABI and checks Python parity."""
import ctypes as c
from pathlib import Path
import shutil
import subprocess
import pytest
from zuim.policy import PROFILES, check_request

@pytest.fixture(scope="module")
def native(tmp_path_factory):
    cc = shutil.which("cc")
    if cc is None:
        pytest.fail("Native preflight qualification requires a C compiler")
    root = Path(__file__).resolve().parents[1] / "native"
    out = tmp_path_factory.mktemp("native") / "libzuim_preflight.so"
    subprocess.run([cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                    "-I", str(root / "include"), str(root / "src" / "zuim_preflight.c"),
                    "-o", str(out)], check=True, timeout=30)
    lib = c.CDLL(str(out))
    lib.zuim_preflight_request.argtypes = [c.c_uint32]*4
    lib.zuim_preflight_request.restype = c.c_uint32
    lib.zuim_preflight_budget_bytes.argtypes = [c.c_uint32]
    lib.zuim_preflight_budget_bytes.restype = c.c_uint64
    for name in ("zuim_preflight_abi_version", "zuim_preflight_model_status"):
        fn = getattr(lib, name)
        fn.argtypes = []
        fn.restype = c.c_uint32
    return lib

def test_model_unavailable(native):
    assert native.zuim_preflight_abi_version() == 1
    assert native.zuim_preflight_model_status() == 3
    assert native.zuim_preflight_budget_bytes(0) == 0
    assert native.zuim_preflight_request(0,1,0,1) == 1

@pytest.mark.parametrize("profile,name", [(1,"eco"),(2,"standard"),(3,"compatibility")])
def test_profile_parity(native, profile, name):
    p = PROFILES[name]
    assert native.zuim_preflight_budget_bytes(profile) == p.peak_ram_mib * 1048576
    for i,o,b in [(1,0,1),(p.max_context,0,1),(p.max_context-1,1,1),
                  (p.max_context,1,1),(1,0,2),(0,0,1),(1,0,0),(2**32-1,2**32-1,1)]:
        try:
            check_request(p,input_tokens=i,output_tokens=o,batch=b)
            expected = True
        except ValueError:
            expected = False
        assert (native.zuim_preflight_request(profile,i,o,b) == 0) == expected
