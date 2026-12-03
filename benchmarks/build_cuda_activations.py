"""Build package PTX from the CUDA derivative generator with NVRTC 12.4."""

import argparse
import ctypes as ct
from pathlib import Path
import runpy


STENCILS = {
    '1': (1, ()),
    '1_1_1': (1, ((1, 1),)),
    '2': (2, ()),
    '2_1_1': (2, ((1, 1),)),
    '2_1_2': (2, ((1, 2),)),
    '2_2_2': (2, ((2, 2),)),
    '2_1_1_1_2': (2, ((1, 1), (1, 2))),
    '2_1_1_2_2': (2, ((1, 1), (2, 2))),
    '2_1_2_2_2': (2, ((1, 2), (2, 2))),
    '2_1_1_1_2_2_2': (2, ((1, 1), (1, 2), (2, 2))),
    '3_1_1_2_2_3_3': (3, ((1, 1), (2, 2), (3, 3))),
}


def cuda_source(stencil, body, pullback):
    verb = 'pullback' if pullback else 'forward'
    kernel = f'nexde_cuda_{verb}_{stencil}'
    others = 'const float* activation, const float* adjoint,' if pullback else 'const float* bias,'
    source = (f'extern "C" __global__ void {kernel}(const float* linear, {others} '
              f'float* out, unsigned int width, unsigned int stride) {{\n{body}\n}}\n')
    return kernel, source


class NVRTC:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library.resolve()))
        self.lib.nvrtcGetErrorString.argtypes = [ct.c_int]
        self.lib.nvrtcGetErrorString.restype = ct.c_char_p
        types = {
            'nvrtcCreateProgram': [ct.POINTER(ct.c_void_p), ct.c_char_p, ct.c_char_p, ct.c_int,
                                   ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_char_p)],
            'nvrtcDestroyProgram': [ct.POINTER(ct.c_void_p)],
            'nvrtcCompileProgram': [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_char_p)],
            'nvrtcGetProgramLogSize': [ct.c_void_p, ct.POINTER(ct.c_size_t)],
            'nvrtcGetProgramLog': [ct.c_void_p, ct.POINTER(ct.c_char)],
            'nvrtcGetPTXSize': [ct.c_void_p, ct.POINTER(ct.c_size_t)],
            'nvrtcGetPTX': [ct.c_void_p, ct.POINTER(ct.c_char)],
        }
        for name, arguments in types.items():
            method = getattr(self.lib, name)
            method.argtypes = arguments
            method.restype = ct.c_int

    def require(self, status):
        if status:
            raise RuntimeError(self.lib.nvrtcGetErrorString(status).decode())

    def compile(self, source, name, *, extra_options=()):
        handle, size = ct.c_void_p(), ct.c_size_t()
        self.require(self.lib.nvrtcCreateProgram(ct.byref(handle), source.encode(), f'{name}.cu'.encode(),
                                                0, None, None))
        try:
            flags = (b'--std=c++11', b'--gpu-architecture=compute_75', *extra_options)
            options = (ct.c_char_p * len(flags))(*flags)
            status = self.lib.nvrtcCompileProgram(handle, len(options), options)
            if status:
                self.require(self.lib.nvrtcGetProgramLogSize(handle, ct.byref(size)))
                message = ct.create_string_buffer(size.value)
                self.require(self.lib.nvrtcGetProgramLog(handle, message))
                raise RuntimeError(message.value.decode())
            self.require(self.lib.nvrtcGetPTXSize(handle, ct.byref(size)))
            memory = ct.create_string_buffer(size.value)
            self.require(self.lib.nvrtcGetPTX(handle, memory))
            return memory.value
        finally:
            self.require(self.lib.nvrtcDestroyProgram(ct.byref(handle)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1]
                        / 'src' / 'nexde' / '_gpu_jets.py')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    compiler = NVRTC(args.library)
    generator = runpy.run_path(str(args.source))
    activation, univariate = generator['_activation_source'], generator['_univariate_source']
    sources = {name: activation('cuda', *config, precompiled=True) for name, config in STENCILS.items()}
    sources.update((f'univariate_{order}', univariate('cuda', order, precompiled=True)) for order in (3, 4))
    for stencil, implementations in sources.items():
        for pullback, code in enumerate(implementations):
            name, source = cuda_source(stencil, code, pullback)
            ptx = compiler.compile(source, name)
            if b'.version 8.4' not in ptx or b'.target sm_75' not in ptx:
                raise RuntimeError('regenerate the release assets with NVRTC 12.4 at compute_75')
            (args.output / f'{name}.ptx').write_bytes(ptx)


if __name__ == '__main__':
    main()
