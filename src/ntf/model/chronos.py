from ntf.model.base import ForecastingModel

class ChronosForecastingModel(ForecastingModel):
    """
    A forecasting model that uses the chronos-v2 timeseries foundation model
    from AWS. Huggingface: https://huggingface.co/amazon/chronos-2
    """

    def _train(self, train, val):
        raise NotImplementedError()

    def _predict(self, context):
        raise NotImplementedError()