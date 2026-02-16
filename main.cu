#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

constexpr double PI = 3.14159265358979323846;
constexpr double TWO_PI = 2.0 * PI;
constexpr double DEG2RAD = PI / 180.0;
constexpr double RAD2DEG = 180.0 / PI;

// WGS-84 + Earth constants
constexpr double MU = 398600.4418;          // km^3/s^2
constexpr double RE = 6378.137;             // km
constexpr double F = 1.0 / 298.257223563;   // flattening
constexpr double J2 = 1.08262668e-3;

struct TLE {
    char name[32];
    double incl;    // rad
    double raan;    // rad
    double ecc;     // -
    double argp;    // rad
    double M0;      // rad
    double n0;      // rad/min
    double epochJD;
};

struct Observer {
    double lat; // rad
    double lon; // rad
    double alt; // km
};

struct PassWindow {
    int satIdx;
    int aosIdx;
    int losIdx;
    int maxIdx;
    double maxElDeg;
};

static inline std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(' ');
    size_t b = s.find_last_not_of(' ');
    if (a == std::string::npos) return "";
    return s.substr(a, b - a + 1);
}

double julianDate(int year, int month, int day, int hour, int minute, double sec) {
    if (month <= 2) {
        year--;
        month += 12;
    }
    int A = year / 100;
    int B = 2 - A + A / 4;
    double frac = (hour + (minute + sec / 60.0) / 60.0) / 24.0;
    return std::floor(365.25 * (year + 4716)) + std::floor(30.6001 * (month + 1)) + day + B - 1524.5 + frac;
}

double tleEpochToJD(const std::string& l1) {
    int yy = std::stoi(l1.substr(18, 2));
    double doy = std::stod(l1.substr(20, 12));
    int year = (yy < 57) ? (2000 + yy) : (1900 + yy);

    bool leap = (year % 4 == 0 && (year % 100 != 0 || year % 400 == 0));
    int mdays[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (leap) mdays[1] = 29;

    int dayInt = static_cast<int>(std::floor(doy));
    double fracDay = doy - dayInt;

    int month = 1;
    int day = dayInt;
    for (int i = 0; i < 12; ++i) {
        if (day > mdays[i])
            day -= mdays[i];
        else {
            month = i + 1;
            break;
        }
    }

    double secTotal = fracDay * 86400.0;
    int hh = static_cast<int>(secTotal / 3600.0);
    secTotal -= hh * 3600.0;
    int mm = static_cast<int>(secTotal / 60.0);
    secTotal -= mm * 60.0;

    return julianDate(year, month, day, hh, mm, secTotal);
}

TLE parseTLE(const std::string& name, const std::string& l1, const std::string& l2) {
    TLE t{};
    std::snprintf(t.name, sizeof(t.name), "%s", name.c_str());
    t.epochJD = tleEpochToJD(l1);
    t.incl = std::stod(trim(l2.substr(8, 8))) * DEG2RAD;
    t.raan = std::stod(trim(l2.substr(17, 8))) * DEG2RAD;
    t.ecc = std::stod("0." + trim(l2.substr(26, 7)));
    t.argp = std::stod(trim(l2.substr(34, 8))) * DEG2RAD;
    t.M0 = std::stod(trim(l2.substr(43, 8))) * DEG2RAD;
    double n_rev_day = std::stod(trim(l2.substr(52, 11)));
    t.n0 = n_rev_day * TWO_PI / 1440.0;
    return t;
}

std::vector<TLE> loadTLEFile(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Failed to open TLE file: " + path);

    std::vector<TLE> sats;
    std::string a, b, c;
    while (std::getline(in, a)) {
        if (a.empty()) continue;
        if (!std::getline(in, b) || !std::getline(in, c)) break;
        sats.push_back(parseTLE(a, b, c));
    }
    return sats;
}

__device__ double wrap2pi(double x) {
    x = fmod(x, TWO_PI);
    if (x < 0.0) x += TWO_PI;
    return x;
}

__device__ void keplerToECI(double a, double e, double i, double raan, double argp, double M, double& x, double& y, double& z) {
    double E = M;
    for (int k = 0; k < 12; ++k) {
        double f = E - e * sin(E) - M;
        double fp = 1.0 - e * cos(E);
        E -= f / fp;
    }

    double cosE = cos(E), sinE = sin(E);
    double nu = atan2(sqrt(1.0 - e * e) * sinE, cosE - e);
    double r = a * (1.0 - e * cosE);

    double u = argp + nu;
    double cu = cos(u), su = sin(u);
    double cO = cos(raan), sO = sin(raan);
    double ci = cos(i), si = sin(i);

    x = r * (cO * cu - sO * su * ci);
    y = r * (sO * cu + cO * su * ci);
    z = r * (su * si);
}

__device__ void eciToEcef(double x, double y, double z, double gmst, double& xe, double& ye, double& ze) {
    double c = cos(gmst), s = sin(gmst);
    xe = c * x + s * y;
    ye = -s * x + c * y;
    ze = z;
}

__device__ void observerEcef(double lat, double lon, double alt, double& x, double& y, double& z) {
    double e2 = F * (2.0 - F);
    double sl = sin(lat), cl = cos(lat);
    double N = RE / sqrt(1.0 - e2 * sl * sl);
    x = (N + alt) * cl * cos(lon);
    y = (N + alt) * cl * sin(lon);
    z = (N * (1.0 - e2) + alt) * sl;
}

__device__ void sunEciApprox(double jd, double& sx, double& sy, double& sz) {
    // Low-cost solar position approximation (sufficient for shadow test)
    double n = jd - 2451545.0;
    double L = wrap2pi((280.460 + 0.9856474 * n) * DEG2RAD);
    double g = wrap2pi((357.528 + 0.9856003 * n) * DEG2RAD);
    double lambda = L + (1.915 * DEG2RAD) * sin(g) + (0.020 * DEG2RAD) * sin(2.0 * g);
    double eps = (23.439 - 0.0000004 * n) * DEG2RAD;

    // Unit vector from Earth to Sun in ECI
    sx = cos(lambda);
    sy = cos(eps) * sin(lambda);
    sz = sin(eps) * sin(lambda);
}

__device__ bool isSunlit(double x, double y, double z, double jd) {
    // Cylindrical shadow approximation
    double sx, sy, sz;
    sunEciApprox(jd, sx, sy, sz);

    double rdot = x * sx + y * sy + z * sz;
    if (rdot > 0.0) return true; // dayside hemisphere

    // Distance from Earth-Sun axis
    double r2 = x * x + y * y + z * z;
    double d2 = r2 - rdot * rdot;
    return d2 > (RE * RE);
}

__device__ double refractDeg(double elDeg) {
    // Bennett (1982) correction in arcminutes, valid near horizon and above
    if (elDeg < -1.0) return 0.0;
    double denom = tan((elDeg + 10.3 / (elDeg + 5.11)) * DEG2RAD);
    if (fabs(denom) < 1e-8) return 0.0;
    double R_arcmin = 1.02 / denom;
    return R_arcmin / 60.0;
}

__global__ void elevationKernel(const TLE* tles, int satCount, Observer obs, double startJD, double stepSec, int nSteps,
                                bool requireSunlit, bool applyRefraction, double* elevOutDeg) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = satCount * nSteps;
    if (idx >= total) return;

    int sat = idx / nSteps;
    int t = idx % nSteps;

    TLE tle = tles[sat];
    double tsec = t * stepSec;
    double jd = startJD + tsec / 86400.0;

    // SGP4-like near-Earth secular model (compact/high-throughput)
    double n = tle.n0 / 60.0;      // rad/s
    double a = cbrt(MU / (n * n)); // km
    double p = a * (1.0 - tle.ecc * tle.ecc);

    double fac = 1.5 * J2 * RE * RE * sqrt(MU) / (pow(p, 2.0) * pow(a, 1.5));
    double c2i = cos(tle.incl) * cos(tle.incl);

    double raan_dot = -fac * cos(tle.incl);
    double argp_dot = 0.5 * fac * (5.0 * c2i - 1.0);
    double M_dot = n + 0.5 * fac * sqrt(1.0 - tle.ecc * tle.ecc) * (3.0 * c2i - 1.0);

    double raan = wrap2pi(tle.raan + raan_dot * tsec);
    double argp = wrap2pi(tle.argp + argp_dot * tsec);
    double M = wrap2pi(tle.M0 + M_dot * tsec);

    // ECI satellite
    double x, y, z;
    keplerToECI(a, tle.ecc, tle.incl, raan, argp, M, x, y, z);

    if (requireSunlit && !isSunlit(x, y, z, jd)) {
        elevOutDeg[idx] = -90.0;
        return;
    }

    // GMST approx
    double d = jd - 2451545.0;
    double gmst = wrap2pi((280.46061837 + 360.98564736629 * d) * DEG2RAD);

    // ECEF sat
    double xs, ys, zs;
    eciToEcef(x, y, z, gmst, xs, ys, zs);

    // ECEF observer
    double xo, yo, zo;
    observerEcef(obs.lat, obs.lon, obs.alt, xo, yo, zo);

    // Topocentric vector
    double dx = xs - xo, dy = ys - yo, dz = zs - zo;

    double slat = sin(obs.lat), clat = cos(obs.lat);
    double slon = sin(obs.lon), clon = cos(obs.lon);

    // ENU
    double east = -slon * dx + clon * dy;
    double north = -slat * clon * dx - slat * slon * dy + clat * dz;
    double up = clat * clon * dx + clat * slon * dy + slat * dz;

    double el = atan2(up, sqrt(east * east + north * north)) * RAD2DEG;
    if (applyRefraction) el += refractDeg(el);

    elevOutDeg[idx] = el;
}

std::string jdToIsoUTC(double jd) {
    double Z = floor(jd + 0.5);
    double Ff = (jd + 0.5) - Z;

    double A = Z;
    if (Z >= 2299161) {
        int alpha = static_cast<int>((Z - 1867216.25) / 36524.25);
        A = Z + 1 + alpha - alpha / 4;
    }

    double B = A + 1524;
    double C = floor((B - 122.1) / 365.25);
    double D = floor(365.25 * C);
    double E = floor((B - D) / 30.6001);

    double day = B - D - floor(30.6001 * E) + Ff;
    int month = (E < 14) ? static_cast<int>(E - 1) : static_cast<int>(E - 13);
    int year = (month > 2) ? static_cast<int>(C - 4716) : static_cast<int>(C - 4715);

    int d = static_cast<int>(floor(day));
    double frac = day - d;
    int hh = static_cast<int>(frac * 24.0);
    int mm = static_cast<int>((frac * 24.0 - hh) * 60.0);
    int ss = static_cast<int>(round(((((frac * 24.0) - hh) * 60.0) - mm) * 60.0));

    if (ss == 60) {
        ss = 0;
        mm++;
    }
    if (mm == 60) {
        mm = 0;
        hh++;
    }

    std::ostringstream o;
    o << std::setfill('0') << year << "-" << std::setw(2) << month << "-" << std::setw(2) << d << "T" << std::setw(2)
      << hh << ":" << std::setw(2) << mm << ":" << std::setw(2) << ss << "Z";
    return o.str();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0]
                  << " <tle_file> [lat_deg lon_deg alt_km duration_h step_s mask_deg sunlit_only(0/1) refraction(0/1)]\n";
        return 1;
    }

    std::string tleFile = argv[1];
    double latDeg = (argc > 2) ? std::stod(argv[2]) : 12.9716;
    double lonDeg = (argc > 3) ? std::stod(argv[3]) : 77.5946;
    double altKm = (argc > 4) ? std::stod(argv[4]) : 0.92;
    double durationH = (argc > 5) ? std::stod(argv[5]) : 24.0;
    double stepSec = (argc > 6) ? std::stod(argv[6]) : 10.0;
    double maskDeg = (argc > 7) ? std::stod(argv[7]) : 10.0;
    bool sunlitOnly = (argc > 8) ? (std::stoi(argv[8]) != 0) : true;
    bool refraction = (argc > 9) ? (std::stoi(argv[9]) != 0) : true;

    auto sats = loadTLEFile(tleFile);
    if (sats.empty()) {
        std::cerr << "No valid satellites in " << tleFile << "\n";
        return 1;
    }

    Observer obs{latDeg * DEG2RAD, lonDeg * DEG2RAD, altKm};

    // Start from earliest epoch for consistency
    double startJD = sats[0].epochJD;
    for (const auto& s : sats) startJD = std::min(startJD, s.epochJD);

    int nSteps = static_cast<int>(durationH * 3600.0 / stepSec) + 1;
    int satCount = static_cast<int>(sats.size());
    int total = satCount * nSteps;

    TLE* dTLE = nullptr;
    double* dElev = nullptr;
    cudaMalloc(&dTLE, satCount * sizeof(TLE));
    cudaMalloc(&dElev, total * sizeof(double));
    cudaMemcpy(dTLE, sats.data(), satCount * sizeof(TLE), cudaMemcpyHostToDevice);

    int block = 256;
    int grid = (total + block - 1) / block;
    elevationKernel<<<grid, block>>>(dTLE, satCount, obs, startJD, stepSec, nSteps, sunlitOnly, refraction, dElev);
    cudaDeviceSynchronize();

    std::vector<double> elev(total);
    cudaMemcpy(elev.data(), dElev, total * sizeof(double), cudaMemcpyDeviceToHost);

    cudaFree(dTLE);
    cudaFree(dElev);

    // Extract passes per satellite
    for (int s = 0; s < satCount; ++s) {
        std::vector<PassWindow> passes;
        bool inPass = false;
        PassWindow cur{};

        for (int t = 0; t < nSteps; ++t) {
            double el = elev[s * nSteps + t];
            bool vis = el > maskDeg;
            if (!inPass && vis) {
                inPass = true;
                cur = {s, t, t, t, el};
            } else if (inPass && vis) {
                cur.losIdx = t;
                if (el > cur.maxElDeg) {
                    cur.maxElDeg = el;
                    cur.maxIdx = t;
                }
            } else if (inPass && !vis) {
                inPass = false;
                passes.push_back(cur);
            }
        }
        if (inPass) passes.push_back(cur);

        std::cout << "\n=== " << sats[s].name << " | passes: " << passes.size() << " ===\n";
        for (size_t k = 0; k < passes.size(); ++k) {
            double aosJD = startJD + (passes[k].aosIdx * stepSec) / 86400.0;
            double maxJD = startJD + (passes[k].maxIdx * stepSec) / 86400.0;
            double losJD = startJD + (passes[k].losIdx * stepSec) / 86400.0;

            std::cout << "Pass " << (k + 1) << " | AOS " << jdToIsoUTC(aosJD) << " | MAX " << jdToIsoUTC(maxJD) << " ("
                      << std::fixed << std::setprecision(1) << passes[k].maxElDeg << " deg)"
                      << " | LOS " << jdToIsoUTC(losJD) << "\n";
        }
    }

    return 0;
}
