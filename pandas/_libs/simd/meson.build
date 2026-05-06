# All architectures we might support
# Key is the architecture name used in file suffixes and macros
is_msvc_syntax = cxx.get_argument_syntax() == 'msvc'
simd_x86_flags = {
    'sse2': is_msvc_syntax ? ['/arch:SSE2'] : ['-msse2'],
    'avx2': is_msvc_syntax ? ['/arch:AVX2'] : ['-mavx2'],
    'avx512cd': is_msvc_syntax ? ['/arch:AVX512'] : ['-mavx512cd'],
}

simd_config = configuration_data()
supported_simd_archs = {}
if get_option('simd').allowed()
    if host_machine.cpu_family() == 'aarch64'
        supported_simd_archs += {'neon': []}
        simd_config.set('PANDAS_HAVE_NEON', 1)
    elif host_machine.cpu_family() in ['x86', 'x86_64']
        foreach name, flags : simd_x86_flags
            if cxx.has_multi_arguments(flags)
                supported_simd_archs += {name: flags}
                simd_config.set('PANDAS_HAVE_@0@'.format(name.to_upper()), 1)
            endif
        endforeach
    endif
endif

# Ensure scalar version on all architectures for now...
simd_config.set('PANDAS_HAVE_SCALAR', 1)

configure_file(
    output: 'pandas_simd_config.h',
    configuration: simd_config,
)

simd_config_inc = include_directories('.')

moments_libs = []
foreach arch_name, arch_flags : supported_simd_archs
    moments_libs += static_library(
        'moments_simd_@0@'.format(arch_name),
        'moments_inst_@0@.cpp'.format(arch_name),
        include_directories: [inc_pd],
        dependencies: [xsimd_dep],
        cpp_args: arch_flags + [
            '-DPANDAS_SIMD_@0@'.format(arch_name.to_upper()),
        ],
    )
endforeach

moments_libs += static_library(
    'moments_base',
    'moments.cpp',
    include_directories: [inc_pd],
    dependencies: [xsimd_dep],
)

moments_simd_dep = declare_dependency(
    link_with: moments_libs,
    include_directories: [inc_pd],
)
