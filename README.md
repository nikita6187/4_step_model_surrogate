# A Proof of Concept for a Deep Learning Surrogate for the 4 Step Model in Transport Planning

Part of the master thesis of Nikita Makarov.


## Project Goal

Develop a deep learning surrogate for the 4 step model focusing on the following aspects:
- Automatic callibration by doing fine tuned training
- Uncertainty quantification by creating a classification model instead of regression
- Fast forward processing, as deep learning models require <5 seconds for one pass


## Folder Structure

- Data Generation - Has all the data generation files
  - Augmented - Using existing networks to generate new ones
  - Synthetic - Completely procedurally generated cities
- Data Importer - Importing and processing files
- Experiments - All experiments are in this folder
- Literature Review - Various papers and overview
- Organisation - Various resources for master thesis organisation


### Command Line Running

If not running in Pycharm, run ```export PYTHONPATH=$PATHONPATH:`pwd` ``` before the python command.


## Citing

Please cite the work as following:

```
@article{Narayanan.2024,
author = {Narayanan, Santhanakrishnan and Makarov, Nikita and Antoniou, Constantinos},
title = {Graph neural networks as strategic transport modelling alternative - A proof of concept for a surrogate},
journal = {IET Intelligent Transport Systems},
volume = {18},
number = {11},
pages = {2059-2077},
doi = {https://doi.org/10.1049/itr2.12551},
url = {https://ietresearch.onlinelibrary.wiley.com/doi/abs/10.1049/itr2.12551},
year = {2024}
}

@misc{Makarov.2024,
author = {Makarov,  Nikita and Narayanan,  Santhanakrishnan and Antoniou,  Constantinos},
title = {Development of a graph neural network surrogate for travel demand modelling},
publisher = {arXiv},
year = {2024},
doi = {10.48550/ARXIV.2408.07726},
url = {https://arxiv.org/abs/2408.07726},
}


```


