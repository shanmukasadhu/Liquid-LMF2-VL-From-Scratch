

from transformers import PretrainedConfig
from transformers.utils import logging


logger = logging.get_logger(__name__)


class Lfm2VlConfig(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`Lfm2VlForConditionalGeneration`]. It is used to instantiate an
    Lfm2Vl model according to the specified arguments, defining the model architecture.

    Configuration objects inherit from [`PreTrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PreTrainedConfig`] for more information.

    Args:
        vision_config (`dict`,  *optional*):
            Dictionary of configuration options used to initialize vision config.
        text_config (`dict`, *optional*):
            Dictionary of configuration options used to initialize text config.
        image_token_id (`int`, *optional*, defaults to 396):
            The image token index to encode the image prompt.
        projector_hidden_act (`str`, *optional*, defaults to `"gelu"`):
            The activation function used by the multimodal projector.
        projector_hidden_size (`int`, *optional*, defaults to 2560):
            The hidden size of the multimodal projector.
        projector_bias (`bool`, *optional*, defaults to `True`):
            Whether to use bias in the multimodal projector.
        downsample_factor (`int`, *optional*, defaults to 2):
            The downsample_factor factor of the vision backbone.
    """

    model_type = "lfm2_vl"
    is_composition = True

    def __init__(
        self,
        vision_config=None,
        text_config=None,
        image_token_id=396,
        projector_hidden_act="gelu",
        projector_hidden_size=2560,
        projector_bias=True,
        projector_use_layernorm=True,
        downsample_factor=2,
        **kwargs,
    ):
        self.image_token_id = image_token_id
        self.projector_hidden_act = projector_hidden_act
        self.projector_hidden_size = projector_hidden_size
        self.projector_bias = projector_bias
        self.projector_use_layernorm = projector_use_layernorm
        self.downsample_factor = downsample_factor

        # Handle vision_config - convert dict to Config object
        if vision_config is None:
            vision_config = {}
            print("vision_config is None. Initializing the Siglip2VisionConfig with default values.")
            logger.info("vision_config is None. Initializing the Siglip2VisionConfig with default values.")

        if isinstance(vision_config, dict):
            print("Using Vision Config directly")
            from .configuration_siglip2 import Siglip2VisionConfig
            vision_config = Siglip2VisionConfig(**vision_config)

        self.vision_config = vision_config

        # Handle text_config - convert dict to Config object
        if text_config is None:
            text_config = {}
            logger.info("text_config is None. Initializing config with default values.")

        # For text_config, create a PretrainedConfig object
        if isinstance(text_config, dict):
            # Create a minimal PretrainedConfig subclass
            class Lfm2Config(PretrainedConfig):
                model_type = "lfm2"
                def __init__(self, **kwargs):
                    super().__init__(**kwargs)
                    for key, value in kwargs.items():
                        setattr(self, key, value)

            text_config = Lfm2Config(**text_config)

        self.text_config = text_config

        super().__init__(**kwargs)


__all__ = ["Lfm2VlConfig"]
