__version__ = "0.1.0"


def __getattr__(name):
	if name == "LaughsEncoder":
		from .encoder import LaughsEncoder

		return LaughsEncoder
	if name == "LaughsDecoder":
		from .decoder.laughs_decoder import LaughsDecoder

		return LaughsDecoder
	raise AttributeError(f"module 'laughs' has no attribute '{name}'")


__all__ = ["LaughsEncoder", "LaughsDecoder"]
