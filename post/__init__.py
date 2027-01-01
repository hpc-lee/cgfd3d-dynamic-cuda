"""Post-processing and plotting helpers for cgfd3d 3-D output files."""

from .netcdf_io import (
    gather_coord,
    gather_fault_stations,
    gather_media,
    gather_metric,
    gather_pgvad,
    gather_slice,
    gather_snap,
    open_netcdf,
)
from .fault_matlab import (
    calculateMw,
    convsrc_latlon2cart,
    creat_source_info,
    creat_value_file,
    draw_PG_V_A_D,
    draw_seismo_fault,
    draw_slip,
    draw_slip_init_t0,
    draw_sliprate,
    draw_sliprate_3cmp,
    draw_snaps_fault,
    fault_num_time,
    gather_fault,
    gather_fault_1tlay,
    gather_fault_coord,
    gather_fault_final,
    gather_fault_media,
    gather_fault_notime,
    src_export,
)
from .draw_grid_coord import draw_grid_coord
from .draw_media import draw_media
from .draw_metric import draw_metric
from .draw_fault import (
    draw_fault,
    draw_fault_stations,
    draw_pgvad,
    moment_rate,
)
from .draw_snap import draw_snap
from .draw_slice import draw_slice
from .draw_seismo_recv import draw_seismo_recv

__all__ = [
    "gather_coord",
    "gather_fault",
    "gather_fault_1tlay",
    "gather_fault_coord",
    "gather_fault_final",
    "gather_fault_media",
    "gather_fault_notime",
    "fault_num_time",
    "gather_fault_stations",
    "gather_media",
    "gather_metric",
    "gather_pgvad",
    "gather_slice",
    "gather_snap",
    "open_netcdf",
    "draw_grid_coord",
    "draw_media",
    "draw_metric",
    "draw_fault",
    "draw_fault_stations",
    "draw_slip",
    "draw_sliprate",
    "draw_sliprate_3cmp",
    "draw_slip_init_t0",
    "draw_seismo_fault",
    "draw_PG_V_A_D",
    "draw_snaps_fault",
    "calculateMw",
    "creat_source_info",
    "creat_value_file",
    "src_export",
    "convsrc_latlon2cart",
    "draw_pgvad",
    "moment_rate",
    "draw_snap",
    "draw_slice",
    "draw_seismo_recv",
]
