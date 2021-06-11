from data_importer.DataRawPreProcessorBase import DataRawPreProcessorBase


class DataRawPreProcessorIdentity(DataRawPreProcessorBase):
    """
    Preprocessor that does nothing to data. Used for testing purposes.
    """

    def process_data(self, data_in):
        return data_in

