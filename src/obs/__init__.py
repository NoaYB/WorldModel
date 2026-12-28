"""Simulator-independent observation layer.

`ir` defines the contract; `adapters/` map simulators onto it; `render/` turns it
into the two modalities a multimodal model consumes (a string and an RGB array);
`observability.py` holds every leak assertion.
"""
