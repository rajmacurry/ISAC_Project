"""5G NR numerology and the radar limits it implies."""
from dataclasses import dataclass

C = 3e8  # speed of light [m/s]


@dataclass
class NRParams:
    fc: float = 3.5e9      # carrier frequency [Hz]
    mu: int = 1            # numerology: SCS = 15 kHz * 2^mu
    n_rb: int = 273        # resource blocks (273 RB = 100 MHz at 30 kHz)
    n_slots: int = 20      # slots processed (20 slots at mu=1 = one 10 ms frame)

    @property
    def df(self):          # subcarrier spacing [Hz]
        return 15e3 * 2 ** self.mu

    @property
    def N(self):           # active subcarriers
        return 12 * self.n_rb

    @property
    def M(self):           # OFDM symbols (14 per slot, normal CP)
        return 14 * self.n_slots

    @property
    def T(self):           # useful symbol duration [s]
        return 1 / self.df

    @property
    def Tcp(self):         # normal cyclic prefix [s] (approx.)
        return 144 / 2048 * self.T

    @property
    def Tsym(self):        # total OFDM symbol duration [s]
        return self.T + self.Tcp

    @property
    def lam(self):         # wavelength [m]
        return C / self.fc

    @property
    def B(self):           # occupied bandwidth [Hz]
        return self.N * self.df

    @property
    def range_res(self):   # [m]
        return C / (2 * self.B)

    @property
    def range_max(self):   # ISI-free range, CP limit [m]
        return C * self.Tcp / 2

    @property
    def vel_res(self):     # [m/s]
        return self.lam / (2 * self.M * self.Tsym)

    @property
    def vel_max(self):     # max unambiguous velocity, +/- [m/s]
        return self.lam / (4 * self.Tsym)

    def summary(self):
        print(f"Bandwidth          : {self.B/1e6:.1f} MHz")
        print(f"Range resolution   : {self.range_res:.2f} m")
        print(f"Max range (CP)     : {self.range_max:.0f} m")
        print(f"Velocity resolution: {self.vel_res:.2f} m/s")
        print(f"Max velocity       : +/-{self.vel_max:.0f} m/s")
