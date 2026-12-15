"""Run local freestanding arithmetic tests in an LLVM execution engine.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: test the actual C expressions continuously without device or serial services
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: private 4096-word arrays, compiled in the calling host process
TAPE-NATIVE LOOP: exercise volatile arithmetic, undo and readback against independent oracles
REPRO: python3 -B v16/native_chain.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1
"""

import ctypes as c
import hashlib
from pathlib import Path
import platform
import resource
import subprocess

HERE = Path(__file__).resolve().parent
FLAGS = ("-pipe","-S","-x","c","-std=c11","-m64","-O2","-fPIC","-ffreestanding",
         "-fno-asynchronous-unwind-tables","-fno-unwind-tables","-fno-stack-protector",
         "-mno-mmx","-mno-sse","-mno-sse2","-mno-80387","-Wall","-Wextra","-Werror",
         "-Wno-unused-function","-Wno-unused-const-variable")
PTR = c.c_void_p
U32 = c.c_uint32
U8 = c.c_uint8
LIBRARY = "libLLVM.so.21.1"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def backend():
    if platform.machine()!="x86_64" or c.sizeof(PTR)!=8:
        raise RuntimeError("Native math tests require x86-64")
    lib = c.CDLL(LIBRARY)

    def api(name,result,*args):
        fn = getattr(lib,"LLVM"+name)
        fn.argtypes=args
        fn.restype=result
        return fn

    for name in ("X86TargetInfo","X86Target","X86TargetMC","X86AsmPrinter","X86AsmParser"):
        api("Initialize"+name,None)()
    api("LinkInMCJIT",None)()
    return api


class MathUnit:
    """A local compiler test only. Sources come from this checkout.

    Problem inputs enter as typed data after compilation. No guest boot,
    privileged operations, user-provided programs or system services.
    Keep the execution engine alive for as long as its functions are used.
    """

    def __init__(self, source):
        resource.setrlimit(resource.RLIMIT_CORE,(0,resource.getrlimit(resource.RLIMIT_CORE)[1]))
        api = backend()
        asm = subprocess.check_output(["gcc",*FLAGS,"-o","-","-"],input=source.encode(),
                                      cwd=HERE,timeout=120)
        self.source_sha256=digest(source.encode())
        self.assembly_sha256=digest(asm)
        module=api("ModuleCreateWithName",PTR,c.c_char_p)(b"catalytic_math")
        asm+=b"\n.text\n"
        api("SetModuleInlineAsm2",None,PTR,c.c_char_p,c.c_size_t)(module,asm,len(asm))
        # Requesting an IR function materializes the translation unit alongside
        # the symbols from GCC. An assembly-only module may remain lazy.
        typ=api("FunctionType",PTR,PTR,PTR,c.c_uint,c.c_int)(api("VoidType",PTR)(),None,0,0)
        entry=api("AddFunction",PTR,PTR,c.c_char_p,PTR)(module,b"materialize",typ)
        block=api("AppendBasicBlock",PTR,PTR,c.c_char_p)(entry,b"entry")
        builder=api("CreateBuilder",PTR)()
        api("PositionBuilderAtEnd",None,PTR,PTR)(builder,block)
        api("BuildRetVoid",PTR,PTR)(builder)
        api("DisposeBuilder",None,PTR)(builder)
        self.engine=PTR()
        error=c.c_char_p()
        create=api("CreateExecutionEngineForModule",c.c_int,c.POINTER(PTR),PTR,c.POINTER(c.c_char_p))
        if create(c.byref(self.engine),module,c.byref(error)):
            message=error.value
            api("DisposeMessage",None,c.c_char_p)(error)
            raise RuntimeError(message)
        self._dispose=api("DisposeExecutionEngine",None,PTR)
        self._lookup=api("GetFunctionAddress",c.c_uint64,PTR,c.c_char_p)
        if not self._lookup(self.engine,b"materialize"):
            self.close()
            raise RuntimeError("Missing math unit")

    def function(self,name,result,*args):
        if not self.engine:
            raise RuntimeError("Use after close")
        address=self._lookup(self.engine,name.encode("ascii"))
        if not address:
            raise ValueError("No function "+name)
        return c.CFUNCTYPE(result,*args)(address)

    def close(self):
        if self.engine:
            self._dispose(self.engine)
            self.engine=None

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
