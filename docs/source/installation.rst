Installation
============

.. rst-class:: lead

SPINE has two practical installation modes:

- **Container-first** for full reconstruction, training, and inference workloads. This is the recommended way to run SPINE because the release-tagged SPINE image provides a compatible PyTorch ecosystem together with LArCV.
- **Local pip installation** for post-processing, analysis, visualization, documentation, or development workflows that do not need the full ML stack.

Recommended: Container Workflow
-------------------------------

For end-to-end SPINE usage, start from the SPINE image published for the matching SPINE release. Use an explicit release tag when you want a pinned runtime. When in doubt, use ``latest`` or omit the tag entirely, which is equivalent for Docker-style image references.

Docker path:

.. code-block:: bash

   # Equivalent to: docker pull ghcr.io/deeplearnphysics/spine
   docker pull ghcr.io/deeplearnphysics/spine:latest

   # Pin to a specific release when reproducibility matters
   docker pull ghcr.io/deeplearnphysics/spine:<release>

Apptainer / Singularity path:

.. code-block:: bash

   # Equivalent to omitting the tag entirely in the Docker image reference
   apptainer pull spine_latest.sif docker://ghcr.io/deeplearnphysics/spine:latest

   # Pin to a specific release when desired
   apptainer pull spine_<release>.sif docker://ghcr.io/deeplearnphysics/spine:<release>

Both paths use the same released SPINE image. Docker is usually simpler on workstations; Apptainer or Singularity is the usual choice on shared HPC systems.

This image includes the hard-to-maintain runtime stack used by SPINE, including PyTorch, CUDA support, torch-geometric packages, MinkowskiEngine, and LArCV2.

Run a SPINE job with Docker:

.. code-block:: bash

   # Latest published image
   docker run --gpus all -v $(pwd):/workspace \
     ghcr.io/deeplearnphysics/spine:latest \
       spine --config /workspace/config/uresnet/uresnet_train.yaml --source /workspace/data.h5

   # Pinned release image
   docker run --gpus all -v $(pwd):/workspace \
     ghcr.io/deeplearnphysics/spine:<release> \
       spine --config /workspace/config/uresnet/uresnet_train.yaml --source /workspace/data.h5

On Apple Silicon macOS systems, keep using the published SPINE image as
``linux/amd64`` by passing ``--platform=linux/amd64`` to ``docker run``:

.. code-block:: bash

    docker run --platform=linux/amd64 --gpus all -v $(pwd):/workspace \
       ghcr.io/deeplearnphysics/spine:<release> \
          spine --config /workspace/config/uresnet/uresnet_train.yaml --source /workspace/data.h5

For Jupyter notebook/lab use specifically, avoid the Docker Desktop
combination of Apple Virtualization Framework **with** Rosetta enabled. The
Jupyter kernel handshake may stall in that setup even though normal SPINE CLI
commands still run. Apple Virtualization Framework without Rosetta and Docker
VMM have both been verified to work for Jupyter with the published image.

Run a SPINE job with Apptainer:

.. code-block:: bash

   # Latest published image
   apptainer exec --nv spine_latest.sif \
       spine --config /workspace/config/uresnet/uresnet_train.yaml --source /workspace/data.h5

   # Or run a pinned release image
   apptainer exec --nv spine_<release>.sif \
       spine --config /workspace/config/uresnet/uresnet_train.yaml --source /workspace/data.h5

Local pip Installation
----------------------

Use a local pip installation when you only need post-processing, analysis, visualization, documentation, or lightweight development without the full PyTorch and LArCV runtime.

Core Package
~~~~~~~~~~~~

For the minimal core package:

.. code-block:: bash

   pip install spine

This installs the base Python dependencies declared in ``pyproject.toml``. In practice, that includes the main numerical, tabular, configuration, and I/O packages used by SPINE, such as:

- ``numpy``
- ``scipy``
- ``pandas``
- ``PyYAML``
- ``h5py``
- ``numba``
- ``numexpr``
- ``psutil``
- ``tqdm``

Optional Python Extras
~~~~~~~~~~~~~~~~~~~~~~

Machine Learning Runtime
++++++++++++++++++++++++

Installing ML dependencies locally is possible, but it is not the preferred path for most users because the PyTorch ecosystem and LArCV compatibility are the hard part of getting SPINE running reliably.

There is deliberately no ``spine[model]`` extra. A small extra cannot provide
the complete model runtime honestly: PyTorch, torch-geometric, torch-scatter,
torch-cluster, MinkowskiEngine, CUDA, and LArCV must be selected as a compatible
set for the host platform. Use the released SPINE container, or install that
stack manually before installing SPINE.

Visualization Tools
+++++++++++++++++++

For analysis and visualization without the full ML stack:

.. code-block:: bash

   pip install spine[viz]

Development Tools
+++++++++++++++++

For package development and documentation work:

.. code-block:: bash

   pip install spine[dev]

Python And Dependency Requirements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Python 3.10 or newer
- The base dependencies installed by ``pip install spine``
- Optional extras depending on the workflow:

   - ``spine[viz]`` for plotting and visualization
   - ``spine[dev]`` for testing, linting, packaging, documentation, and all
     pip-installable optional features

For GPU acceleration outside the container, you must ensure that CUDA-compatible PyTorch and the rest of the SPINE ML dependency stack are installed consistently.

Development From Source
~~~~~~~~~~~~~~~~~~~~~~~

For local development from source:

.. code-block:: bash

   git clone https://github.com/DeepLearnPhysics/spine.git
   cd spine
   pip install -e .[dev]

If you are developing reconstruction or model code, doing this inside the released SPINE container is usually the lowest-friction setup.

Experimental spconv backend
---------------------------

MinkowskiEngine remains the default and supports CPU execution. Images built
from this revision also install ``spconv-cu124==2.3.8`` with
``cumm-cu124==0.7.11``. Select the backend in the run configuration.

.. code-block:: yaml

   base:
     sparse_backend: spconv
     dtype: float32
     precision: tf32

An explicit backend takes precedence over the environment variable below.
Each process binds its sparse layer classes once. For direct Python use,
set the environment variable before importing sparse models. Start a new
process to change engines.

.. code-block:: bash

   SPINE_SPARSE_BACKEND=spconv spine --config config.yaml

The optional ``base.precision`` controls computation. Omit it or use ``null``
to retain existing math settings. Explicit policies require ``base.dtype``
to remain ``float32`` for inputs and parameters.

* ``fp32`` disables TF32 for the model forward and backward passes.
* ``tf32`` permits TF32 in eligible PyTorch and spconv operations on Ampere
  or newer NVIDIA GPUs. It does not force every kernel to use TF32.
* ``fp16`` is experimental and requires CUDA, spconv and a UResNet backbone.
  The stem and task heads run in FP32. Internal sparse features and
  convolution weights use FP16 during execution. Training checkpoints
  include the gradient scaler alongside the FP32 model and optimizer state.

Math flags are restored after each pass. Use a fresh process for each
spconv precision policy. The backend can reuse convolution algorithms
selected during warm-up even after the TF32 setting changes. Avoid
concurrent calls with different policies in the same process.

Use a CUDA device for spconv training. The initial adapter targets 3D UResNet
with odd submanifold kernels and paired stride-two encoder and decoder layers.
Inverse convolution requires the original encoder map. Generative transpose,
anisotropic kernels, continuous interpolation and unions of different sparse
maps are unsupported. Ghost masking can require such unions.

Model weights retain MinkowskiEngine names and shapes. For a training warm
start from another backend, set ``resume: false`` in the training configuration.
The manager rejects cross-backend optimizer restores. Historical checkpoints
without a backend tag are treated as MinkowskiEngine checkpoints.

To compare both engines in a checkout with the GPU wheels, explicitly expose
a GPU before starting pytest. The repository test configuration otherwise
defaults to CPU.

.. code-block:: bash

   CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -m pytest test/test_model/test_sparse/test_spconv.py -v

The separate CPU forward comparison uses the CPU-only spconv wheel in place
of the CUDA variant. The 2.3.8 CPU wheel requests a CUDA stream in convolution
backward, so use MinkowskiEngine for CPU training. Install only one spconv
and cumm variant per environment.
