from .wgin_conv import WGINConv
try:
    from .gine_conv import GINEConv
except Exception:  # pragma: no cover
    GINEConv = None
try:
    from .gatv2_conv import GATv2Conv
except Exception:  # pragma: no cover
    GATv2Conv = None
try:
    from .gcn_conv import GCNConv
except Exception:  # pragma: no cover
    GCNConv = None
try:
    from .GraphSAGE_conv import SAGEConv
except Exception:  # pragma: no cover
    SAGEConv = None
try:
    from .gat_conv import GATConv
except Exception:  # pragma: no cover
    GATConv = None
try:
    from .Graph_conv import GraphConv
except Exception:  # pragma: no cover
    GraphConv = None
