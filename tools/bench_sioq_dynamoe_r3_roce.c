/*
 * SiOQ-DynaMoE Round 3 — Track 5D ConnectX-7 RoCEv2 One-Sided RDMA_READ Disaggregated Companion Benchmark.
 *
 * Proves zero-remote-CPU one-sided IBV_WR_RDMA_READ fetching of SIOQHI01 hot-expert records
 * (0.75 MiB Option B +2b records and 2.34 MiB Option A FP6 records, 48-expert waves)
 * across spark1-mesh <-> spark2-mesh over 200 Gbps ConnectX-7 RoCEv2!
 *
 * Build: gcc -O3 -o bench_sioq_roce bench_sioq_dynamoe_r3_roce.c -libverbs -lpthread
 * Server (spark1): ./bench_sioq_roce server <dev_name> <gid_idx> <tcp_port>
 * Client (spark2): ./bench_sioq_roce client <dev_name> <gid_idx> <server_ip> <tcp_port>
 */
#include <arpa/inet.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define POOL_BYTES (256ULL * 1024ULL * 1024ULL) /* 256 MiB disaggregated companion slab */
#define MAX_WR     64

struct qp_info {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint32_t lid;
    uint64_t addr;
    uint8_t  gid[16];
};

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t crc32c_buf(const uint8_t *p, size_t n) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        crc ^= p[i];
        for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0x82F63B78u & (uint32_t)-(int32_t)(crc & 1u));
    }
    return ~crc;
}

static int tcp_exchange(int is_server, const char *ip, int port, const struct qp_info *loc, struct qp_info *rem) {
    int fd = -1, cfd = -1;
    if (is_server) {
        fd = socket(AF_INET, SOCK_STREAM, 0);
        int opt = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        struct sockaddr_in sa = {0};
        sa.sin_family = AF_INET;
        sa.sin_addr.s_addr = INADDR_ANY;
        sa.sin_port = htons((uint16_t)port);
        if (bind(fd, (struct sockaddr *)&sa, sizeof(sa)) < 0 || listen(fd, 1) < 0) return -1;
        cfd = accept(fd, NULL, NULL);
        close(fd);
    } else {
        cfd = socket(AF_INET, SOCK_STREAM, 0);
        struct sockaddr_in sa = {0};
        sa.sin_family = AF_INET;
        sa.sin_port = htons((uint16_t)port);
        inet_pton(AF_INET, ip, &sa.sin_addr);
        for (int tries = 0; tries < 30; ++tries) {
            if (connect(cfd, (struct sockaddr *)&sa, sizeof(sa)) == 0) break;
            usleep(100000);
        }
    }
    if (cfd < 0) return -1;
    if (write(cfd, loc, sizeof(*loc)) != (ssize_t)sizeof(*loc)) { close(cfd); return -1; }
    if (read(cfd, rem, sizeof(*rem)) != (ssize_t)sizeof(*rem)) { close(cfd); return -1; }
    return cfd;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s server <dev> <gid_idx> <port> | client <dev> <gid_idx> <ip> <port>\n", argv[0]);
        return 1;
    }
    int is_server = (strcmp(argv[1], "server") == 0);
    const char *dev_name = argv[2];
    int gid_idx = atoi(argv[3]);
    const char *ip = is_server ? NULL : argv[4];
    int port = atoi(is_server ? argv[4] : argv[5]);

    int ndev = 0;
    struct ibv_device **devs = ibv_get_device_list(&ndev);
    struct ibv_device *dev = NULL;
    for (int i = 0; i < ndev; ++i) {
        if (strcmp(ibv_get_device_name(devs[i]), dev_name) == 0) { dev = devs[i]; break; }
    }
    if (!dev) { fprintf(stderr, "RDMA device %s not found\n", dev_name); return 2; }
    struct ibv_context *ctx = ibv_open_device(dev);
    struct ibv_pd *pd = ibv_alloc_pd(ctx);
    struct ibv_cq *cq = ibv_create_cq(ctx, 256, NULL, NULL, 0);

    uint8_t *buf = aligned_alloc(65536, POOL_BYTES);
    if (!buf) { fprintf(stderr, "alloc failed\n"); return 3; }
    if (is_server) {
        for (size_t i = 0; i < POOL_BYTES; i += 4) {
            uint32_t v = (uint32_t)(i * 2654435761u ^ 0x514F5131u);
            memcpy(buf + i, &v, 4);
        }
    } else {
        memset(buf, 0, POOL_BYTES);
    }

    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    struct ibv_mr *mr = ibv_reg_mr(pd, buf, POOL_BYTES, access);
    if (!mr) { fprintf(stderr, "ibv_reg_mr failed\n"); return 4; }

    struct ibv_qp_init_attr qia = {0};
    qia.send_cq = cq;
    qia.recv_cq = cq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = 128;
    qia.cap.max_recv_wr = 16;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    struct ibv_qp *qp = ibv_create_qp(pd, &qia);

    struct ibv_qp_attr attr = {0};
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = 1;
    attr.qp_access_flags = IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) {
        fprintf(stderr, "INIT failed\n"); return 5;
    }

    struct ibv_port_attr pattr = {0};
    ibv_query_port(ctx, 1, &pattr);
    union ibv_gid gid;
    ibv_query_gid(ctx, 1, gid_idx, &gid);

    struct qp_info loc = {0}, rem = {0};
    loc.qpn = qp->qp_num;
    loc.psn = is_server ? 0x12345u : 0x54321u;
    loc.rkey = mr->rkey;
    loc.lid = pattr.lid;
    loc.addr = (uint64_t)(uintptr_t)buf;
    memcpy(loc.gid, gid.raw, 16);

    int cfd = tcp_exchange(is_server, ip, port, &loc, &rem);
    if (cfd < 0) { fprintf(stderr, "tcp_exchange failed\n"); return 6; }

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = IBV_MTU_4096;
    attr.dest_qp_num = rem.qpn;
    attr.rq_psn = rem.psn;
    attr.max_dest_rd_atomic = 16;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.dlid = rem.lid;
    attr.ah_attr.sl = 0;
    attr.ah_attr.src_path_bits = 0;
    attr.ah_attr.port_num = 1;
    attr.ah_attr.grh.sgid_index = (uint8_t)gid_idx;
    attr.ah_attr.grh.hop_limit = 64;
    memcpy(attr.ah_attr.grh.dgid.raw, rem.gid, 16);
    if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                      IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER)) {
        fprintf(stderr, "RTR failed\n"); return 7;
    }

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = loc.psn;
    attr.max_rd_atomic = 16;
    if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                      IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC)) {
        fprintf(stderr, "RTS failed\n"); return 8;
    }

    // Sync barrier
    uint32_t expected_crc = is_server ? crc32c_buf(buf, 786432) : 0;
    uint32_t peer_crc = 0;
    if (write(cfd, &expected_crc, 4) != 4 || read(cfd, &peer_crc, 4) != 4) return 9;

    if (is_server) {
        // Wait for client done signal (zero CPU used during client's one-sided RDMA_READs!)
        char done = 0;
        (void)read(cfd, &done, 1);
    } else {
        // Run two real DynaMoE wave sizes:
        // 1) Option B +2b wave: 48 experts * 786,432 B (0.75 MiB) = 36.0 MiB
        // 2) Option A FP6 wave: 48 experts * 2,457,600 B (2.34 MiB) = 112.5 MiB
        const size_t rec_sizes[2] = { 786432, 2457600 };
        const char *labels[2] = { "optb_plus2b_48e", "opta_fp6_48e" };
        double bw_gbps[2] = {0}, wave_ms[2] = {0};
        int crc_ok = 0;

        for (int t = 0; t < 2; ++t) {
            size_t rec = rec_sizes[t];
            int n_exp = 48;
            int iters = 20;
            // Warmup 2 waves
            for (int w = 0; w < 2 + iters; ++w) {
                double t0 = now_s();
                for (int e = 0; e < n_exp; ++e) {
                    size_t off = (size_t)e * rec;
                    struct ibv_sge sge = { .addr = (uint64_t)(uintptr_t)(buf + off), .length = (uint32_t)rec, .lkey = mr->lkey };
                    struct ibv_send_wr wr = {0}, *bad = NULL;
                    wr.wr_id = (uint64_t)e;
                    wr.sg_list = &sge;
                    wr.num_sge = 1;
                    wr.opcode = IBV_WR_RDMA_READ;
                    wr.send_flags = (e == n_exp - 1) ? IBV_SEND_SIGNALED : 0;
                    wr.wr.rdma.remote_addr = rem.addr + off;
                    wr.wr.rdma.rkey = rem.rkey;
                    if (ibv_post_send(qp, &wr, &bad)) { fprintf(stderr, "post_send failed\n"); return 10; }
                }
                struct ibv_wc wc;
                while (ibv_poll_cq(cq, 1, &wc) == 0) {}
                if (wc.status != IBV_WC_SUCCESS) { fprintf(stderr, "WC err %d\n", wc.status); return 11; }
                double dt = now_s() - t0;
                if (w >= 2) {
                    wave_ms[t] += dt * 1000.0;
                }
                if (t == 0 && w == 0) {
                    crc_ok = (crc32c_buf(buf, 786432) == peer_crc);
                }
            }
            wave_ms[t] /= (double)iters;
            bw_gbps[t] = ((double)(n_exp * rec) / 1e9) / (wave_ms[t] / 1000.0);
        }
        printf("{\"device\":\"%s\",\"gid_idx\":%d,\"crc32c_exact\":%s,"
               "\"%s\":{\"experts\":48,\"bytes\":%zu,\"wave_ms_avg\":%.3f,\"gb_per_s\":%.2f},"
               "\"%s\":{\"experts\":48,\"bytes\":%zu,\"wave_ms_avg\":%.3f,\"gb_per_s\":%.2f}}\n",
               dev_name, gid_idx, crc_ok ? "true" : "false",
               labels[0], (size_t)48 * rec_sizes[0], wave_ms[0], bw_gbps[0],
               labels[1], (size_t)48 * rec_sizes[1], wave_ms[1], bw_gbps[1]);
        char done = 1;
        (void)write(cfd, &done, 1);
    }

    close(cfd);
    ibv_destroy_qp(qp);
    ibv_dereg_mr(mr);
    ibv_destroy_cq(cq);
    ibv_dealloc_pd(pd);
    ibv_close_device(ctx);
    ibv_free_device_list(devs);
    free(buf);
    return 0;
}
