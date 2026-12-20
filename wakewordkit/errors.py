class WakeWordKitError(Exception):
    pass


class ConfigurationError(WakeWordKitError):
    pass


class AudioFrameError(WakeWordKitError):
    pass


class ModelError(WakeWordKitError):
    pass


class StreamError(WakeWordKitError):
    pass
