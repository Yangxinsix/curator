"""Node inputs and edge conventions for Curator's Torch message layers."""


def register_builtins() -> None:
    from curator.layer.interaction import (
        ConvNetLayer,
        PainnMessage,
        RealAgnosticInteractionBlock,
        RealAgnosticResidualInteractionBlock,
    )

    from .torch import register_message_passing

    register_message_passing(PainnMessage, inputs=(0,))
    # NequIP's self-connection uses the initial chemical embedding (sc_attr).
    register_message_passing(ConvNetLayer, inputs=(0, 2))
    # Both MACE families, including their density variants, use (sender, receiver)
    # edges and a species-dependent skip tensor product.
    for layer in (RealAgnosticInteractionBlock, RealAgnosticResidualInteractionBlock):
        register_message_passing(layer, inputs=(0, 1), reverse_edges=True)
