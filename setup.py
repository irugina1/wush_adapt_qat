from setuptools import find_packages, setup

setup(
    name='qllmt',
    version='0.2.0',
    description='Simulated low-precision LLM finetuning (pure PyTorch, no compiled kernels)',
    packages=find_packages(include=['qllmt', 'qllmt.*']),
    python_requires='>=3.10',
)
