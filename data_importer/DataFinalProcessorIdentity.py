from data_importer.DataFinalProcessorBase import DataFinalProcessorBase


class DataFinalProcessorIdentity(DataFinalProcessorBase):
    """
    Processor that does nothing to data. Used for testing purposes.
    """

    def __call__(self, data_in):
        return data_in


