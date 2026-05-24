from setuptools import setup, find_packages

setup(
    name="hemotcn",
    version="0.1.0",
    description="Hemodynamic correction for widefield calcium imaging (TCN-based)",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0",
        "numpy>=1.24",
        "scipy>=1.10",
        "pandas>=1.5",
        "pyyaml>=6.0",
        "tqdm>=4.0",
        "h5py>=3.0",
    ],
    extras_require={
        "nwb":  ["pynwb>=2.0"],
        "dev":  ["pytest", "matplotlib"],
    },
    package_data={
        "hemotcn": ["../weights/registry.yaml"],
    },
    include_package_data=True,
)
