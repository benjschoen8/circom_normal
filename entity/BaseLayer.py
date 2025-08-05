class BaseLayer:
    def __init__(self):
        pass

    def getLayerId(self):
        return self.layerId

    def getLayerType(self):
        # Default: class name without "Layer"
        return self.__class__.__name__.replace("Layer", "")

    def getLayerInputName(self):
        return f"{self.getLayerType()}_{self.getLayerId()}_input"

    def getLayerWeightName(self):
        return f"{self.getLayerType()}_{self.getLayerId()}_weights"

    def generate_circom_code(self):
        raise NotImplementedError("Subclasses must implement generate_circom_code()")
