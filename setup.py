"""
Setup script for stream-ml: Stream-Based Continual Learning with Apache Flink.
COMPSCI 532 – Systems for Data Science, Final Project.
"""

from setuptools import setup, find_packages

setup(
    name="stream-ml",
    version="0.1.0",
    description=(
        "Stream-Based Continual Learning: semi-supervised online learning "
        "on a PyFlink DataStream with active labeling budget and concept drift."
    ),
    packages=find_packages(exclude=["tests*", "experiments*"]),
    # PyFlink has no wheels for Python 3.13 or 3.14.
    # Use Python 3.11 or 3.12 (3.11 recommended).
    python_requires=">=3.9,<3.13",
    install_requires=[
        "apache-flink>=1.18.0,<2.2.0",
        "scikit-learn>=1.5.0,<2.0.0",
        "modAL-python>=0.4.1",
        "mlflow>=2.13.0,<3.0.0",
        "numpy>=1.26.0,<3.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=8.1",
            "pytest-cov>=5.0",
            "matplotlib>=3.8",
            "pandas>=2.2",
        ]
    },
    entry_points={
        "console_scripts": [
            "stream-ml=main:main",
        ]
    },
)
