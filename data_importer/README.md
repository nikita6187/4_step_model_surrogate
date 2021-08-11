# Data Importer

See `example.py` for an example.

# Structure

0. Data Converter 
    - Run once, after the data has been generated
    - Takes as input the raw json data, and saves it as a pickle object of a list of networkx graphs
    - Allow to import multiple folders

<br/>

----------------------------------------------------    

<br/>

1. Data Loader
    - Done at every training (optionally cached)    
    - Takes as input the path to the pickle object produced by the Data Converter, and produces list of networkx graphs
    
<br/>

2. Data Raw Preprocessor
    - Base class 
    - Does processing of networkx objects (e.g. converting to line graphs)
    - Takes as input list of networkx graph and outputs a list of networkx graphs
        - A number of prepocessors can be stacked

<br/>

3. Numpy Converter
    - Converts the Networkx objects into numpy arrays
    - Splits data into input and output objects

<br/>    

4. Data Final Processor
    - Takes numpy objects as input and outputs numpy objects
    - Does e.g. normalization
    - Can also be stacked arbitrarily

<br/>

5. Data Splitter
   - Takes final dataset and splits into training/validation/test sets
