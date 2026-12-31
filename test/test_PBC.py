import numpy as np

from mumaxplus import Ferromagnet, Grid, World
import mumaxplus.util.shape as shape

RTOL = 1e-3  # 0.1%


def max_relative_error(result, wanted):
    err = np.linalg.norm(result - wanted, axis=0)
    relerr = err / np.linalg.norm(wanted, axis=0)
    return np.max(relerr)


def simulate(mask):
    """Creates a mumax⁺ world with the same settings as the
    PBC1.mx3 test in mumax³ without PBC.
    """
    c = 5e-9
    nx = 128
    ny = int(nx / 2)

    # === mumax⁺ ===
    world = World(cellsize=(c, c, c))
    # Repeating the floating-coordinate shape can put boundary cells on
    # different sides of a rectangle in FP64. Tile the actual discrete mask.
    magnet = Ferromagnet(
        world, Grid((nx * 5, ny * 5, 1)), geometry=np.tile(mask, (1, 5, 5))
    )
    magnet.msat = 1000e3
    magnet.aex = 10e-12
    magnet.alpha = 1
    magnet.magnetization = (1.0, 0.1, 0.01)

    return world, magnet


def simulate_PBC(corners=False):
    """Creates a mumax⁺ world with the same settings as the
    PBC1.mx3 test in mumax³ with PBC.
    """
    c = 5e-9
    nx = 128
    ny = int(nx / 2)

    # === mumax⁺ PBC ===
    world_PBC = World(
        cellsize=(c, c, c), mastergrid=Grid((nx, ny, 0)), pbc_repetitions=(2, 2, 0)
    )
    r_PBC = shape.Rectangle(nx / 2 * c, ny / 2 * c)
    r_PBC.translate((nx / 2) * c, (ny / 2) * c, 0)

    if not corners:
        magnet_PBC = Ferromagnet(
            world_PBC,
            Grid((nx, ny, 1)),
            geometry=r_PBC.repeat((0, 0, None), ((nx) * c, (ny) * c, None)),
        )
    else:
        magnet_PBC = Ferromagnet(
            world_PBC,
            Grid((nx, ny, 1)),
            geometry=r_PBC.repeat((0, 0, None), ((nx) * c, (ny) * c, None)).translate(
                nx / 2 * c, ny / 2 * c, 0
            ),
        )
    magnet_PBC.msat = 1000e3
    magnet_PBC.aex = 10e-12
    magnet_PBC.alpha = 1
    magnet_PBC.magnetization = (1.0, 0.1, 0.01)

    return world_PBC, magnet_PBC


class TestPBC:
    def test_PBC_demag(self):
        """Check if the demagnetization fields of the central magnet in the simulation
        without PBC is the same as the one in the simulation with PBC.
        """
        nx = 128
        ny = int(nx / 2)
        world_PBC, magnet_PBC = simulate_PBC()
        mask = magnet_PBC.geometry
        world, magnet = simulate(mask)
        result = magnet_PBC.demag_field.eval()
        wanted = magnet.demag_field.eval()[:, :, 2*ny:3*ny, 2*nx:3*nx]
        assert mask.sum() == (nx // 2) * (ny // 2)
        np.testing.assert_array_equal(magnet.geometry[:, 2*ny:3*ny, 2*nx:3*nx], mask)
        assert (result[:, ~mask] == 0).all() and (wanted[:, ~mask] == 0).all()
        err = max_relative_error(result[:, mask], wanted[:, mask])
        assert err < RTOL

    def test_PBC_run_center(self):
        """Perform the same comparison with the PBC as in mumax³ with the magnet in the center."""
        world_PBC, magnet_PBC = simulate_PBC()
        world_PBC.timesolver.run(1e-9)
        av_mag = magnet_PBC.magnetization.average()
        err = max_relative_error(
            result=av_mag, wanted=np.array([0.89947968, 0.23352228, -0.00010287])
        )
        assert err < RTOL

    def test_PBC_run_corners(self):
        """Perform the same comparison with the PBC as in mumax³ with the magnet in the corners."""
        world_PBC, magnet_PBC = simulate_PBC(True)
        world_PBC.timesolver.run(1e-9)
        av_mag = magnet_PBC.magnetization.average()
        err = max_relative_error(
            result=av_mag, wanted=np.array([0.89947968, 0.23352228, -0.00010287])
        )
        assert err < RTOL
