// High-performance C++17 kernels for skeleton preprocessing and feature extraction.
// Compiled with: g++ -O3 -march=native -shared -fPIC _fast_kernels.cpp -o _fast_kernels.so

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

extern "C" {

// ---------------------------------------------------------------------------
// 1. Parametric Pose NMS across all frames of a PackedSkeleton
// ---------------------------------------------------------------------------
int nms_packed_c(
    int32_t num_frames,
    const int32_t* frame_offsets,   // (T + 1,)
    int32_t num_joints,             // V
    const float* pose_xy,           // (N, V, 2)
    const float* pose_conf,         // (N, V)
    const float* boxes,             // (N, 4)
    const float* box_conf,          // (N,)
    const int32_t* tids,            // (N,)
    float mu,
    float delta1,
    float delta2,
    float gamma_thresh,
    int32_t match_thresh,
    float score_thresh,
    float alpha,
    float area_thresh,
    int32_t* out_frame_offsets,     // (T + 1,)
    float* out_pose_xy,             // (N, V, 2)
    float* out_pose_conf,           // (N, V)
    float* out_boxes,               // (N, 4)
    float* out_box_conf,            // (N,)
    int32_t* out_tids               // (N,)
) {
    const int V = num_joints;
    const float inv_delta1 = 1.0f / delta1;
    const float inv_delta2 = 1.0f / delta2;

    std::vector<float> scores_clean;
    std::vector<float> tanh_scores;
    std::vector<float> human_scores;
    std::vector<float> ref_dists;
    std::vector<uint8_t> active;
    std::vector<int32_t> cluster;
    std::vector<float> merged_xy(static_cast<size_t>(V) * 2);
    std::vector<float> merged_conf(static_cast<size_t>(V));
    std::vector<float> score_sum(static_cast<size_t>(V));

    int32_t out_n = 0;
    out_frame_offsets[0] = 0;

    for (int32_t f = 0; f < num_frames; ++f) {
        const int32_t s = frame_offsets[f];
        const int32_t e = frame_offsets[f + 1];
        const int32_t m = e - s;
        if (m <= 0) {
            out_frame_offsets[f + 1] = out_n;
            continue;
        }

        scores_clean.resize(static_cast<size_t>(m) * V);
        tanh_scores.resize(static_cast<size_t>(m) * V);
        human_scores.resize(m);
        ref_dists.resize(m);
        active.assign(m, 1);

        for (int32_t i = 0; i < m; ++i) {
            const int32_t g = s + i;
            float sum_s = 0.0f;
            const float* pc = pose_conf + static_cast<size_t>(g) * V;
            for (int k = 0; k < V; ++k) {
                float sc = pc[k] == 0.0f ? 1e-5f : pc[k];
                scores_clean[static_cast<size_t>(i) * V + k] = sc;
                tanh_scores[static_cast<size_t>(i) * V + k] = std::tanh(sc * inv_delta1);
                sum_s += sc;
            }
            human_scores[i] = sum_s / static_cast<float>(V);
            const float* bx = boxes + static_cast<size_t>(g) * 4;
            float w = bx[2] - bx[0];
            float h = bx[3] - bx[1];
            ref_dists[i] = alpha * (w > h ? w : h);
        }

        int32_t remaining = m;
        while (remaining > 0) {
            int32_t pick = -1;
            float best_score = -1.0f;
            for (int32_t i = 0; i < m; ++i) {
                if (active[i] && human_scores[i] > best_score) {
                    best_score = human_scores[i];
                    pick = i;
                }
            }
            if (pick < 0) break;

            const float ref_dist = ref_dists[pick];
            const float pck_ref = ref_dist < 7.0f ? ref_dist : 7.0f;
            const float* pick_xy = pose_xy + static_cast<size_t>(s + pick) * V * 2;
            const float* pick_tanh = tanh_scores.data() + static_cast<size_t>(pick) * V;

            cluster.clear();
            for (int32_t i = 0; i < m; ++i) {
                if (!active[i]) continue;
                if (i == pick) {
                    cluster.push_back(i);
                    continue;
                }
                const float* cand_xy = pose_xy + static_cast<size_t>(s + i) * V * 2;
                const float* cand_tanh = tanh_scores.data() + static_cast<size_t>(i) * V;

                float score_dist_sum = 0.0f;
                float point_dist_sum = 0.0f;
                int32_t pck_hits = 0;
                for (int k = 0; k < V; ++k) {
                    float dx = pick_xy[2 * k] - cand_xy[2 * k];
                    float dy = pick_xy[2 * k + 1] - cand_xy[2 * k + 1];
                    float d = std::sqrt(dx * dx + dy * dy);
                    if (d <= ref_dist) {
                        score_dist_sum += pick_tanh[k] * cand_tanh[k];
                    }
                    point_dist_sum += std::exp(-d * inv_delta2);
                    if (d <= pck_ref) {
                        ++pck_hits;
                    }
                }
                float simi = score_dist_sum + mu * point_dist_sum;
                if (simi > gamma_thresh || pck_hits >= match_thresh) {
                    cluster.push_back(i);
                }
            }

            for (int32_t ci : cluster) {
                active[ci] = 0;
                --remaining;
            }

            // Check pick max score
            float max_pick_s = 0.0f;
            const float* pick_sc = scores_clean.data() + static_cast<size_t>(pick) * V;
            for (int k = 0; k < V; ++k) {
                if (pick_sc[k] > max_pick_s) max_pick_s = pick_sc[k];
            }
            if (max_pick_s < score_thresh) continue;

            // Merge cluster
            if (cluster.size() == 1) {
                std::memcpy(merged_xy.data(), pick_xy, static_cast<size_t>(V) * 2 * sizeof(float));
                std::memcpy(merged_conf.data(), pick_sc, static_cast<size_t>(V) * sizeof(float));
            } else {
                const float merge_ref = ref_dist < 15.0f ? ref_dist : 15.0f;
                std::fill(merged_xy.begin(), merged_xy.end(), 0.0f);
                std::fill(merged_conf.begin(), merged_conf.end(), 0.0f);
                std::fill(score_sum.begin(), score_sum.end(), 0.0f);

                for (int32_t ci : cluster) {
                    const float* c_xy = pose_xy + static_cast<size_t>(s + ci) * V * 2;
                    const float* c_sc = scores_clean.data() + static_cast<size_t>(ci) * V;
                    for (int k = 0; k < V; ++k) {
                        float dx = pick_xy[2 * k] - c_xy[2 * k];
                        float dy = pick_xy[2 * k + 1] - c_xy[2 * k + 1];
                        if (dx * dx + dy * dy <= merge_ref * merge_ref) {
                            float sc = c_sc[k];
                            score_sum[k] += sc;
                            merged_xy[2 * k] += c_xy[2 * k] * sc;
                            merged_xy[2 * k + 1] += c_xy[2 * k + 1] * sc;
                            merged_conf[k] += sc * sc;
                        }
                    }
                }
                for (int k = 0; k < V; ++k) {
                    if (score_sum[k] > 0.0f) {
                        float inv = 1.0f / score_sum[k];
                        merged_xy[2 * k] *= inv;
                        merged_xy[2 * k + 1] *= inv;
                        merged_conf[k] *= inv;
                    }
                }
            }

            float max_merged_s = 0.0f;
            for (int k = 0; k < V; ++k) {
                if (merged_conf[k] > max_merged_s) max_merged_s = merged_conf[k];
            }
            if (max_merged_s < score_thresh) continue;

            if (area_thresh > 0.0f) {
                float xmin = merged_xy[0], xmax = merged_xy[0];
                float ymin = merged_xy[1], ymax = merged_xy[1];
                for (int k = 1; k < V; ++k) {
                    float x = merged_xy[2 * k], y = merged_xy[2 * k + 1];
                    if (x < xmin) xmin = x;
                    if (x > xmax) xmax = x;
                    if (y < ymin) ymin = y;
                    if (y > ymax) ymax = y;
                }
                if (2.25f * (xmax - xmin) * (ymax - ymin) < area_thresh) continue;
            }

            const int32_t g_pick = s + pick;
            std::memcpy(out_pose_xy + static_cast<size_t>(out_n) * V * 2, merged_xy.data(), static_cast<size_t>(V) * 2 * sizeof(float));
            std::memcpy(out_pose_conf + static_cast<size_t>(out_n) * V, merged_conf.data(), static_cast<size_t>(V) * sizeof(float));
            std::memcpy(out_boxes + static_cast<size_t>(out_n) * 4, boxes + static_cast<size_t>(g_pick) * 4, 4 * sizeof(float));
            out_box_conf[out_n] = box_conf[g_pick];
            out_tids[out_n] = tids[g_pick];
            ++out_n;
        }
        out_frame_offsets[f + 1] = out_n;
    }

    return out_n;
}

// ---------------------------------------------------------------------------
// 2. Exact Hungarian (Jonker-Volgenant / Kuhn-Munkres) + Pose Tracking
// ---------------------------------------------------------------------------
static void solve_hungarian(int n, int m, const std::vector<double>& cost, std::vector<int>& row_match) {
    // Solves rectangular min-cost assignment (handles n <= m and n > m).
    bool transposed = (n > m);
    int r_dim = transposed ? m : n;
    int c_dim = transposed ? n : m;

    std::vector<double> u(r_dim + 1, 0.0), v(c_dim + 1, 0.0);
    std::vector<int> p(c_dim + 1, 0), way(c_dim + 1, 0);

    for (int i = 1; i <= r_dim; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(c_dim + 1, std::numeric_limits<double>::infinity());
        std::vector<uint8_t> used(c_dim + 1, 0);
        do {
            used[j0] = 1;
            int i0 = p[j0];
            double delta = std::numeric_limits<double>::infinity();
            int j1 = 0;
            for (int j = 1; j <= c_dim; ++j) {
                if (!used[j]) {
                    double c_ij = transposed
                        ? cost[static_cast<size_t>(j - 1) * m + (i0 - 1)]
                        : cost[static_cast<size_t>(i0 - 1) * m + (j - 1)];
                    double cur = c_ij - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for (int j = 0; j <= c_dim; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    row_match.assign(n, -1);
    for (int j = 1; j <= c_dim; ++j) {
        if (p[j] > 0) {
            if (!transposed) {
                row_match[p[j] - 1] = j - 1;
            } else {
                row_match[j - 1] = p[j] - 1;
            }
        }
    }
}

static inline void compute_bbox(const float* pose, int V, int C, float& min_x, float& max_x, float& min_y, float& max_y) {
    min_x = max_x = pose[0];
    min_y = max_y = pose[1];
    for (int k = 1; k < V; ++k) {
        float x = pose[k * C];
        float y = pose[k * C + 1];
        if (x < min_x) min_x = x;
        if (x > max_x) max_x = x;
        if (y < min_y) min_y = y;
        if (y > max_y) max_y = y;
    }
}

int pose_track_packed_c(
    int32_t num_frames,
    const int32_t* frame_offsets,
    int32_t num_joints,
    int32_t num_coords,
    const float* pose_xy,
    int32_t threshold,
    float width_ratio,
    float height_ratio,
    int32_t* out_tids
) {
    const int V = num_joints;
    const int C = num_coords;

    struct TrackState {
        int32_t last_frame;
        int32_t last_body_idx;
    };

    std::vector<TrackState> tracks;
    std::vector<int32_t> active_tracks;
    std::vector<double> cost;
    std::vector<int> row_match;
    std::vector<uint8_t> matched_col;

    for (int32_t f = 0; f < num_frames; ++f) {
        const int32_t s = frame_offsets[f];
        const int32_t e = frame_offsets[f + 1];
        const int32_t m = e - s;
        if (m <= 0) continue;

        // Filter active tracks
        size_t write_pos = 0;
        for (size_t i = 0; i < active_tracks.size(); ++i) {
            int32_t tid = active_tracks[i];
            if (tracks[tid].last_frame > f - threshold) {
                active_tracks[write_pos++] = tid;
            }
        }
        active_tracks.resize(write_pos);

        const int n = static_cast<int>(active_tracks.size());
        matched_col.assign(m, 0);

        if (n > 0) {
            cost.resize(static_cast<size_t>(n) * m);
            for (int i = 0; i < n; ++i) {
                const float* p1 = pose_xy + static_cast<size_t>(tracks[active_tracks[i]].last_body_idx) * V * C;
                for (int j = 0; j < m; ++j) {
                    const float* p2 = pose_xy + static_cast<size_t>(s + j) * V * C;
                    double dist_sum = 0.0;
                    for (int k = 0; k < V; ++k) {
                        double sq = 0.0;
                        for (int c = 0; c < C; ++c) {
                            double d = static_cast<double>(p1[k * C + c]) - static_cast<double>(p2[k * C + c]);
                            sq += d * d;
                        }
                        dist_sum += std::sqrt(sq);
                    }
                    cost[static_cast<size_t>(i) * m + j] = dist_sum;
                }
            }

            solve_hungarian(n, m, cost, row_match);

            for (int r = 0; r < n; ++r) {
                int c = row_match[r];
                if (c < 0) continue;
                int32_t tid = active_tracks[r];
                int32_t dt = f - tracks[tid].last_frame;
                const float* p1 = pose_xy + static_cast<size_t>(tracks[tid].last_body_idx) * V * C;
                const float* p2 = pose_xy + static_cast<size_t>(s + c) * V * C;

                float x1_min, x1_max, y1_min, y1_max;
                float x2_min, x2_max, y2_min, y2_max;
                compute_bbox(p1, V, C, x1_min, x1_max, y1_min, y1_max);
                compute_bbox(p2, V, C, x2_min, x2_max, y2_min, y2_max);
                float w = x1_max - x1_min;
                float h = y1_max - y1_min;
                float dx = std::fabs(0.5f * (x2_min + x2_max) - 0.5f * (x1_min + x1_max)) / static_cast<float>(dt);
                float dy = std::fabs(0.5f * (y2_min + y2_max) - 0.5f * (y1_min + y1_max)) / static_cast<float>(dt);
                float rw = (w > 1e-8f) ? (dx / w) : 0.0f;
                float rh = (h > 1e-8f) ? (dy / h) : 0.0f;
                if (rw > width_ratio || rh > height_ratio) {
                    continue;
                }
                tracks[tid].last_frame = f;
                tracks[tid].last_body_idx = s + c;
                out_tids[s + c] = tid;
                matched_col[c] = 1;
            }
        }

        for (int j = 0; j < m; ++j) {
            if (!matched_col[j]) {
                int32_t new_tid = static_cast<int32_t>(tracks.size());
                tracks.push_back({f, s + j});
                active_tracks.push_back(new_tid);
                out_tids[s + j] = new_tid;
            }
        }
    }

    return static_cast<int>(tracks.size());
}

// ---------------------------------------------------------------------------
// 3. Linear Keypoint Interpolation on dense (M, T, V, C) + (M, T, V) conf
// ---------------------------------------------------------------------------
void interp_fill_matrix_c(
    int32_t M,
    int32_t T,
    int32_t V,
    int32_t C,
    float* mat,          // (M, T, V, C) in-place
    const float* conf,   // (M, T, V)
    float threshold
) {
    std::vector<int32_t> good_t;
    good_t.reserve(T);

    for (int32_t m = 0; m < M; ++m) {
        for (int32_t v = 0; v < V; ++v) {
            good_t.clear();
            for (int32_t t = 0; t < T; ++t) {
                if (conf[(m * T + t) * V + v] >= threshold) {
                    good_t.push_back(t);
                }
            }
            if (good_t.empty()) {
                for (int32_t t = 0; t < T; ++t) {
                    if (conf[(m * T + t) * V + v] != 0.0f) {
                        good_t.push_back(t);
                    }
                }
            }
            if (good_t.empty() || static_cast<int32_t>(good_t.size()) == T) {
                continue;
            }

            const int32_t n_good = static_cast<int32_t>(good_t.size());
            int32_t g_pos = 0;
            for (int32_t t = 0; t < T; ++t) {
                while (g_pos < n_good && good_t[g_pos] < t) {
                    ++g_pos;
                }
                if (g_pos < n_good && good_t[g_pos] == t) {
                    continue;
                }
                float* dst = mat + (((m * T + t) * V + v) * C);
                if (g_pos == 0) {
                    const float* src = mat + (((m * T + good_t[0]) * V + v) * C);
                    std::memcpy(dst, src, static_cast<size_t>(C) * sizeof(float));
                } else if (g_pos == n_good) {
                    const float* src = mat + (((m * T + good_t[n_good - 1]) * V + v) * C);
                    std::memcpy(dst, src, static_cast<size_t>(C) * sizeof(float));
                } else {
                    int32_t t0 = good_t[g_pos - 1];
                    int32_t t1 = good_t[g_pos];
                    float alpha = static_cast<float>(t - t0) / static_cast<float>(t1 - t0);
                    const float* s0 = mat + (((m * T + t0) * V + v) * C);
                    const float* s1 = mat + (((m * T + t1) * V + v) * C);
                    for (int32_t c = 0; c < C; ++c) {
                        dst[c] = s0[c] + alpha * (s1[c] - s0[c]);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Fused CPU Feature Extraction for standard 4-branch 2P-GCN
//    Inputs:  joints (M, T, V, C) float32
//    Outputs: out (4, 2*C, T, 2*V, M_out) float32
//    Branches: [joints, joints_relative], [joint_motion, joint_accel],
//              [bones, bone_motion],      [bones, bone_accel]
// ---------------------------------------------------------------------------
void fused_tpgcn_4branch_c(
    int32_t M,
    int32_t T,
    int32_t V,
    int32_t C,
    const float* joints,
    int32_t center_j1,
    int32_t center_j2,
    const int32_t* bone_i1,
    const int32_t* bone_i2,
    int32_t symmetry,
    int32_t copy_pad,
    float* out
) {
    const int32_t C2 = 2 * C;
    const int32_t V2 = 2 * V;
    const int32_t M_out = symmetry ? 2 : 1;
    const size_t total = static_cast<size_t>(4) * C2 * T * V2 * M_out;
    std::memset(out, 0, total * sizeof(float));

    auto write_val = [&](int32_t b, int32_t c, int32_t t, int32_t v_idx, int32_t m_idx, float val) {
        size_t pos = ((((static_cast<size_t>(b) * C2 + c) * T + t) * V2 + v_idx) * M_out) + m_idx;
        out[pos] = val;
    };

    auto emit_person = [&](int32_t p, int32_t b, int32_t c, int32_t t, int32_t v, float val) {
        if (p == 0) {
            write_val(b, c, t, v, 0, val);
            if (symmetry) write_val(b, c, t, V + v, 1, val);
            if (M == 1 && copy_pad) {
                write_val(b, c, t, V + v, 0, val);
                if (symmetry) write_val(b, c, t, v, 1, val);
            }
        } else if (p == 1) {
            write_val(b, c, t, V + v, 0, val);
            if (symmetry) write_val(b, c, t, v, 1, val);
        }
    };

    const int32_t M_eff = M < 2 ? M : 2;
    for (int32_t p = 0; p < M_eff; ++p) {
        const float* jp = joints + static_cast<size_t>(p) * T * V * C;
        for (int32_t t = 0; t < T; ++t) {
            const float* jt = jp + static_cast<size_t>(t) * V * C;
            const float* jt1 = (t >= 1) ? (jp + static_cast<size_t>(t - 1) * V * C) : nullptr;
            const float* jt2 = (t >= 2) ? (jp + static_cast<size_t>(t - 2) * V * C) : nullptr;
            const float* ctr1 = jt + static_cast<size_t>(center_j1) * C;
            const float* ctr2 = jt + static_cast<size_t>(center_j2) * C;

            for (int32_t v = 0; v < V; ++v) {
                const int32_t b1 = bone_i1[v];
                const int32_t b2 = bone_i2[v];
                for (int32_t c = 0; c < C; ++c) {
                    const float j0 = jt[v * C + c];
                    const float ctr_c = 0.5f * (ctr1[c] + ctr2[c]);
                    const float jrel = j0 - ctr_c;
                    const float jmot = (t >= 1) ? (j0 - jt1[v * C + c]) : 0.0f;
                    const float jacc = (t >= 2) ? (j0 - 2.0f * jt1[v * C + c] + jt2[v * C + c]) : 0.0f;

                    const float bone0 = jt[b1 * C + c] - jt[b2 * C + c];
                    float bmot = 0.0f;
                    float bacc = 0.0f;
                    if (t >= 1) {
                        float bone1 = jt1[b1 * C + c] - jt1[b2 * C + c];
                        bmot = bone0 - bone1;
                        if (t >= 2) {
                            float bone2 = jt2[b1 * C + c] - jt2[b2 * C + c];
                            bacc = bone0 - 2.0f * bone1 + bone2;
                        }
                    }

                    emit_person(p, 0, c, t, v, j0);
                    emit_person(p, 0, C + c, t, v, jrel);
                    emit_person(p, 1, c, t, v, jmot);
                    emit_person(p, 1, C + c, t, v, jacc);
                    emit_person(p, 2, c, t, v, bone0);
                    emit_person(p, 2, C + c, t, v, bmot);
                    emit_person(p, 3, c, t, v, bone0);
                    emit_person(p, 3, C + c, t, v, bacc);
                }
            }
        }
    }
}

}  // extern "C"
