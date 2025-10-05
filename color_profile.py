from typing import Dict, Tuple, Optional

class ColorProfileManager:
    """
    Manages named color profiles. In-memory map: name -> (r,g,b)
    Use DataManager to persist/load profiles.
    """

    def __init__(self, initial: Dict[str, Tuple[int,int,int]] = None):
        self._profiles = {} if initial is None else {k: tuple(v) for k,v in initial.items()}

    def list_profiles(self) -> Dict[str, Tuple[int,int,int]]:
        return dict(self._profiles)

    def add_profile(self, name: str, rgb: Tuple[int,int,int]):
        self._profiles[name] = tuple(int(x) for x in rgb)

    def remove_profile(self, name: str):
        if name in self._profiles:
            del self._profiles[name]

    def find_closest(self, rgb: Tuple[int,int,int]) -> Optional[Tuple[str, float]]:
        """
        Returns (name, distance) of the closest profile, or None if no profiles.
        Distance is Euclidean in RGB space.
        """
        if not self._profiles:
            return None
        r,g,b = rgb
        best = None
        best_d = float("inf")
        for name, (cr,cg,cb) in self._profiles.items():
            d = ((r-cr)**2 + (g-cg)**2 + (b-cb)**2) ** 0.5
            if d < best_d:
                best = name
                best_d = d
        return (best, float(best_d))
