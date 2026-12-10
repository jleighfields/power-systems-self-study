"""Citations for the books the course assigns problems from.

The learner owns these Schaum's outlines in print, in the editions listed.
``CHAPTERS`` records chapter titles and first pages transcribed from each book's
table of contents, for the chapters the course uses. Anything else, such as an
appendix, is cited with free text.
"""

BOOKS = {
    "circuits": "Schaum's Electric Circuits, 7th ed. (Nahvi and Edminister)",
    "basic_circuits": "Schaum's Basic Circuit Analysis, 2nd ed. (O'Malley)",
    "nasar": "Schaum's Electric Power Systems (Nasar)",
    "odes": "Schaum's Differential Equations, 5th ed. (Bronson and Costa)",
    "trig": "Schaum's Trigonometry, 6th ed. (Moyer and Ayres)",
    "calculus": "Schaum's Calculus, 7th ed. (Mendelson)",
}

# book key -> chapter number -> (title, first page)
CHAPTERS: dict[str, dict[int, tuple[str, int]]] = {
    "trig": {
        1: ("Angles and Applications", 1),
        2: ("Trigonometric Functions of a General Angle", 10),
        7: ("Variations and Graphs of the Trigonometric Functions", 74),
        8: ("Basic Relationships and Identities", 86),
        9: ("Trigonometric Functions of Two Angles", 94),
        10: ("Sum, Difference, and Product Formulas", 106),
        13: ("Inverses of Trigonometric Functions", 138),
        15: ("Complex Numbers", 156),
    },
    "circuits": {
        3: ("Circuit Laws", 24),
        4: ("Analysis Methods", 37),
        6: ("Waveforms and Signals", 117),
        7: ("First-Order Circuits", 143),
        8: ("Higher-Order Circuits and Complex Frequency", 179),
        9: ("Sinusoidal Steady-State Circuit Analysis", 209),
        10: ("AC Power", 237),
        11: ("Polyphase Circuits", 266),
        12: ("Frequency Response, Filters, and Resonance", 291),
        13: ("Two-Port Networks", 344),
        14: ("Mutual Inductance and Transformers", 368),
        16: ("The Laplace Transform Method", 434),
    },
    "basic_circuits": {
        4: ("DC Circuit Analysis", 54),
        5: ("DC Equivalent Circuits, Network Theorems, and Bridge Circuits", 82),
        8: ("Capacitors and Capacitance", 153),
        9: ("Inductors, Inductance, and PSpice Transient Analysis", 174),
        10: ("Sinusoidal Alternating Voltage and Current", 194),
        11: ("Complex Algebra and Phasors", 217),
        12: ("Basic AC Circuit Analysis, Impedance, and Admittance", 232),
        13: ("Mesh, Loop, Nodal, and PSpice Analyses of AC Circuits", 265),
        14: ("AC Equivalent Circuits, Network Theorems, and Bridge Circuits", 294),
        15: ("Power in AC Circuits", 324),
        16: ("Transformers", 349),
        17: ("Three-Phase Circuits", 384),
    },
    "nasar": {
        1: ("Fundamentals of Electric Power Systems", 1),
        2: ("Power System Representation", 12),
        3: ("Transmission-Line Parameters", 26),
        4: ("Transmission-Line Calculations", 38),
        6: ("Fault Calculations", 74),
        7: ("General Methods for Network Calculations", 96),
        8: ("Power-Flow Studies", 112),
        9: ("Power System Operation and Control", 130),
        10: ("Power System Stability", 146),
    },
    "odes": {
        6: ("Linear First-Order Differential Equations", 42),
        7: ("Applications of First-Order Differential Equations", 50),
        8: ("Linear Differential Equations: Theory of Solutions", 73),
        9: (
            "Second-Order Linear Homogeneous Differential Equations with Constant Coefficients",
            83,
        ),
        11: ("The Method of Undetermined Coefficients", 94),
        13: ("Initial-Value Problems for Linear Differential Equations", 110),
        14: ("Applications of Second-Order Linear Differential Equations", 114),
        15: ("Matrices", 131),
        16: ("e^(At)", 140),
        17: (
            "Reduction of Linear Differential Equations to a System of First-Order Equations",
            148,
        ),
        20: ("Numerical Methods for Solving Second-Order Differential Equations Via Systems", 195),
        21: ("The Laplace Transform", 211),
        22: ("Inverse Laplace Transforms", 224),
        23: ("Convolutions and the Unit Step Function", 233),
        24: (
            "Solutions of Linear Differential Equations with Constant Coefficients by Laplace "
            "Transforms",
            242,
        ),
        25: ("Solutions of Linear Systems by Laplace Transforms", 249),
        26: (
            "Solutions of Linear Differential Equations with Constant Coefficients by Matrix "
            "Methods",
            254,
        ),
        37: ("Qualitative Methods", 339),
    },
    "calculus": {
        16: ("Review of Trigonometry", 139),
        17: ("Differentiation of Trigonometric Functions", 149),
        18: ("Inverse Trigonometric Functions", 163),
        21: ("Differentials. Newton's Method", 185),
        26: ("Exponential and Logarithmic Functions", 227),
        28: ("Exponential Growth and Decay", 243),
        31: ("Techniques of Integration I: Integration by Parts", 275),
        33: ("Techniques of Integration III: Integration by Partial Fractions", 297),
        35: ("Improper Integrals", 313),
        41: ("Polar Coordinates", 363),
        47: ("Taylor and Maclaurin Series. Taylor's Formula with Remainder", 423),
        48: ("Partial Derivatives", 433),
        49: ("Total Differential. Differentiability. Chain Rules", 443),
        59: ("Differential Equations of First and Second Order", 549),
    },
}


def chapter_label(book: str, chapter: int | str) -> str:
    """Describe a chapter for a problem-set table.

    Args:
        book: Key of ``BOOKS``.
        chapter: Chapter number recorded in ``CHAPTERS``, or free text for anything
            not recorded there, such as an appendix.

    Returns:
        For example "Ch. 47 Taylor and Maclaurin Series (p. 423)", or the topic text.

    Raises:
        KeyError: If ``book`` is unknown, or ``chapter`` is a number not in ``CHAPTERS``.
    """
    if book not in BOOKS:
        raise KeyError(f"unknown book {book!r}; expected one of {sorted(BOOKS)}")
    if isinstance(chapter, int):
        title, page = CHAPTERS[book][chapter]
        return f"Ch. {chapter} {title} (p. {page})"
    return chapter
