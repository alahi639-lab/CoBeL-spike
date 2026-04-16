import numpy as np
from numpy.typing import NDArray


def _setup_square(
    size: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int32]]:
    """
    Generate wall segments for a standard square environment.

    Parameters
    ----------
    size : float, optional
        The side length of the square, by default 1.0.

    Returns
    -------
    p1s : NDArray[np.float64]
        Start coordinates (x, y) for each wall segment.
    p2s : NDArray[np.float64]
        End coordinates (x, y) for each wall segment.
    dirs : NDArray[np.int32]
        Direction IDs for each wall (0: Up, 1: Right, 2: Down, 3: Left).
    """
    s = size / 2

    # Coordinates (float64)
    p1s = np.array([(-s, s), (s, s), (s, -s), (-s, -s)], dtype=np.float64)
    p2s = np.array([(s, s), (s, -s), (-s, -s), (-s, s)], dtype=np.float64)

    # Direction IDs (int32)
    dirs = np.array([0, 1, 2, 3], dtype=np.int32)

    return p1s, p2s, dirs


def _setup_rectangular(
    h: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int32]]:
    """
    Generate wall segments for a rectangular environment.

    Parameters
    ----------
    h : float
        The height of the rectangle (width is fixed at 1.0).

    Returns
    -------
    p1s : NDArray[np.float64]
        Start coordinates for each segment.
    p2s : NDArray[np.float64]
        End coordinates for each segment.
    dirs : NDArray[np.int32]
        Direction IDs for each wall.
    """
    w = 1
    hw, hh = w / 2, h / 2
    # Define 4 corners
    p = [(-hw, hh), (hw, hh), (hw, -hh), (-hw, -hh)]
    p1s = np.array([p[0], p[1], p[2], p[3]])
    p2s = np.array([p[1], p[2], p[3], p[0]])
    dirs = np.array([0, 1, 2, 3], dtype=np.int32)

    return p1s, p2s, dirs


def _setup_m(
    corridor_width: float, size: float = 1.0
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int32]]:
    """
    Generate segments for an 'M' shaped maze (multi-corridor).

    Creates a series of inner vertical walls to form parallel corridors
    connected by a top wall.

    Parameters
    ----------
    corridor_width : float
        The width of the vertical corridors.
    size: float, optional
        The side length of the enclosing square.
        
    Returns
    -------
    p1s : NDArray[np.float64]
        Start coordinates for the 12 wall segments.
    p2s : NDArray[np.float64]
        End coordinates for the 12 wall segments.
    dirs : NDArray[np.int32]
        Direction IDs mapped to cardinal axes.
    """
    interval = (size - 3 * corridor_width) / 2
    b = size / 2
    c = corridor_width
    i = interval

    # 1. Define all P1 points (start of wall)
    p1s = np.array(
        [
            [-b, b],  # Top wall
            [-b, b],  # Left outer
            [-b, -b],  # Bottom left corner piece
            [-b + c, -b],  # Inner wall 1 up
            [-b + c, b - c],  # Inner wall 1 top connector
            [-b + c + i, b - c],  # Inner wall 2 down
            [-b + c + i, -b],  # Bottom middle connector
            [-b + 2 * c + i, -b],  # Inner wall 3 up
            [-b + 2 * c + i, b - c],  # Inner wall 3 top connector
            [b - c, b - c],  # Inner wall 4 down
            [b - c, -b],  # Bottom right corner piece
            [b, -b],  # Right outer
        ],
        dtype=np.float64,
    )

    # 2. Define all P2 points (end of wall)
    p2s = np.array(
        [
            [b, b],  # Top wall
            [-b, -b],  # Left outer
            [-b + c, -b],  # Bottom left corner piece
            [-b + c, b - c],  # Inner wall 1 up
            [-b + c + i, b - c],  # Inner wall 1 top connector
            [-b + c + i, -b],  # Inner wall 2 down
            [-b + 2 * c + i, -b],  # Bottom middle connector
            [-b + 2 * c + i, b - c],  # Inner wall 3 up
            [b - c, b - c],  # Inner wall 4 down
            [b - c, -b],  # Bottom right corner piece
            [b, -b],  # Bottom right corner piece
            [b, b],  # Right outer
        ],
        dtype=np.float64,
    )

    # 3. Define direction IDs
    # 0: Up, 1: Right, 2: Down, 3: Left
    dirs = np.array([0, 3, 2, 1, 2, 3, 2, 1, 2, 3, 2, 1], dtype=np.int32)

    return p1s, p2s, dirs


def _setup_l(
    corridor_width: float, size: float = 1.0
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int32]]:
    """
    Generate segments for an 'L' shaped maze.

    Parameters
    ----------
    corridor_width : float
        The thickness of the arms of the L.
    size: float, optional
        The side length of the enclosing square.
        
    Returns
    -------
    p1s : NDArray[np.float64]
        Start coordinates for the 6 wall segments.
    p2s : NDArray[np.float64]
        End coordinates for the 6 wall segments.
    dirs : NDArray[np.int32]
        Direction IDs.
    """
    b = size / 2
    c = corridor_width

    # 1. Define P1 points
    p1s = np.array(
        [
            [-b, b],  # Top-Left Outer
            [-b, -b],  # Bottom-Left Outer (Corner)
            [b, -b],  # Bottom-Right Outer
            [b, -b + c],  # Bottom-Right Inner
            [-b + c, -b + c],  # Inner Corner
            [-b + c, b],  # Top-Left Inner
        ],
        dtype=np.float64,
    )

    # 2. Define P2 points
    p2s = np.array(
        [
            [-b, -b],  # Left wall down
            [b, -b],  # Bottom wall right
            [b, -b + c],  # Right-end cap
            [-b + c, -b + c],  # Inner bottom wall left
            [-b + c, b],  # Inner left wall up
            [-b, b],  # Top-end cap
        ],
        dtype=np.float64,
    )

    # 3. Define direction IDs
    dirs = np.array([3, 2, 1, 0, 1, 0], dtype=np.int32)

    return p1s, p2s, dirs


def _setup_t(
    corridor_width: float, size: float = 1.0
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int32]]:
    """
    Generate segments for a 'T' shaped maze.

    Parameters
    ----------
    corridor_width : float
        The width of the horizontal arm and vertical stem.
    size: float, optional
        The side length of the enclosing square.
        
    Returns
    -------
    p1s : NDArray[np.float64]
        Start coordinates for the 8 wall segments.
    p2s : NDArray[np.float64]
        End coordinates for the 8 wall segments.
    dirs : NDArray[np.int32]
        Direction IDs.
    """
    b = size / 2
    c = corridor_width
    h_c = c / 2  # half corridor for centering the stem

    p1s = np.array(
        [
            [-h_c, -b],
            [-h_c, b - c],  # 0: Stem Left Up
            [-h_c, b - c],
            [-b, b - c],  # 1: Arm Bottom Left
            [-b, b - c],
            [-b, b],  # 2: Left Cap
            [-b, b],
            [b, b],  # 3: Top Wall
            [b, b],
            [b, b - c],  # 4: Right Cap
            [b, b - c],
            [h_c, b - c],  # 5: Arm Bottom Right
            [h_c, b - c],
            [h_c, -b],  # 6: Stem Right Down
            [h_c, -b],
            [-h_c, -b],  # 7: Bottom Cap
        ],
        dtype=np.float64,
    ).reshape(-1, 2)

    p1s_final = p1s[0::2]
    p2s_final = p1s[1::2]
    dirs = np.array([3, 2, 3, 0, 1, 2, 1, 2], dtype=np.int32)

    return p1s_final, p2s_final, dirs


def _setup_plus(
    corridor_width: float, size: float = 1.0
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int32]]:
    """
    Generate segments for a '+' shaped maze (Four-arm tank).

    Parameters
    ----------
    corridor_width : float
        The width of the crossing corridors.
    size: float, optional
        The side length of the enclosing square.

    Returns
    -------
    p1s : NDArray[np.float64]
        Start coordinates for the 12 wall segments.
    p2s : NDArray[np.float64]
        End coordinates for the 12 wall segments.
    dirs : NDArray[np.int32]
        Direction IDs.
    """
    b = size / 2
    c = corridor_width
    h_c = c / 2  # half corridor for centering

    pts = np.array(
        [
            [-h_c, b],
            [h_c, b],  # 0: Top Cap (Horizontal)
            [h_c, b],
            [h_c, h_c],  # 1: Top-Right Inner (Vertical)
            [h_c, h_c],
            [b, h_c],  # 2: Right Arm Top (Horizontal)
            [b, h_c],
            [b, -h_c],  # 3: Right Cap (Vertical)
            [b, -h_c],
            [h_c, -h_c],  # 4: Right Arm Bottom (Horizontal)
            [h_c, -h_c],
            [h_c, -b],  # 5: Bottom-Right Inner (Vertical)
            [h_c, -b],
            [-h_c, -b],  # 6: Bottom Cap (Horizontal)
            [-h_c, -b],
            [-h_c, -h_c],  # 7: Bottom-Left Inner (Vertical)
            [-h_c, -h_c],
            [-b, -h_c],  # 8: Left Arm Bottom (Horizontal)
            [-b, -h_c],
            [-b, h_c],  # 9: Left Cap (Vertical)
            [-b, h_c],
            [-h_c, h_c],  # 10: Left Arm Top (Horizontal)
            [-h_c, h_c],
            [-h_c, b],  # 11: Top-Left Inner (Vertical)
        ],
        dtype=np.float64,
    )

    p1s_final = pts[0::2]
    p2s_final = pts[1::2]
    dirs = np.array([0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 0, 3], dtype=np.int32)

    return p1s_final, p2s_final, dirs
