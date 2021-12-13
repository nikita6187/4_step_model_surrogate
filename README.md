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
@misc{makarov2021,
    author = {Makarov, Nikita and Narayanan, Santhanakrishnan and Antoniou, Constantinos},
    institution = {Transportation Systems Engineering},
    school = {Technical University of Munich},
    title = {Development of a Deep Learning Surrogate for the Four-Step Transportation Model},
    year = 2021,
    url = {https://github.com/nikita68/4_step_model_surrogate}
}

```


