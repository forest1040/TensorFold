/*
 * SiOQ v0.9.2 (`SiOQ-DynaMoE`) ConnectX-7 RoCEv2 Disaggregated Companion Transport.
 *
 * Dual-mode C source:
 *   1) Shared client library for tensorfold-native (dlopen'd via TF_SIOQ_DYNAMOE_RDMA_PEER):
 *        gcc -O3 -shared -fPIC -o libsioq_rdma.so sioq_dynamoe_rdma.c -libverbs -lpthread
 *   2) Disaggregated companion server (serves any SIOQHI01 file with 0% remote CPU during reads):
 *        gcc -O3 -DSIOQ_RDMA_SERVER_MAIN -o sioq_dynamoe_rdma_server sioq_dynamoe_rdma.c -libverbs -lpthread
 *        ./sioq_dynamoe_rdma_server <companion.sioq> <ib_dev> <gid_idx> <tcp_port>
 */
#include <arpa/inet.h>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

struct sioq_qp_info {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint32_t lid;
    uint64_t addr;
    uint64_t file_bytes;
    uint8_t  gid[16];
};

static int read_full(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, p + got, n - got);
        if (r <= 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static int write_full(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = write(fd, p + sent, n - sent);
        if (w <= 0) return -1;
        sent += (size_t)w;
    }
    return 0;
}

static int qp_to_rts(struct ibv_qp *qp, int gid_idx, uint32_t psn, const struct sioq_qp_info *rem) {
    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = 1;
    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) return -1;

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = IBV_MTU_4096;
    attr.dest_qp_num = rem->qpn;
    attr.rq_psn = rem->psn;
    attr.max_dest_rd_atomic = 16;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.dlid = (uint16_t)rem->lid;
    attr.ah_attr.sl = 0;
    attr.ah_attr.src_path_bits = 0;
    attr.ah_attr.port_num = 1;
    memcpy(&attr.ah_attr.grh.dgid, rem->gid, 16);
    attr.ah_attr.grh.sgid_index = (uint8_t)gid_idx;
    attr.ah_attr.grh.hop_limit = 64;
    if (ibv_modify_qp(qp, &attr,
                      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                          IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
        return -2;

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = psn;
    attr.max_rd_atomic = 16;
    if (ibv_modify_qp(qp, &attr,
                      IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                          IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC))
        return -3;
    return 0;
}

typedef struct {
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_cq *cq;
    struct ibv_qp *qp;
    struct ibv_mr *mr;
    uint8_t *local_buf;
    size_t local_len;
    int owned_buf;
    uint64_t rem_addr;
    uint32_t rem_rkey;
    uint64_t rem_file_bytes;
    int ctrl_fd;
} sioq_rdma_client_t;

/* spec format: "<dev>:<gid_idx>:<server_ip>:<port>" e.g. "rocep1s0f0:3:10.201.0.2:19556" */
void *sioq_rdma_open(const char *spec, void *bounce_ptr, size_t bounce_bytes, uint64_t *out_file_bytes) {
    if (!spec) return NULL;
    char dev_name[64] = {0}, ip[64] = {0};
    int gid_idx = 3, port = 19556;
    if (sscanf(spec, "%63[^:]:%d:%63[^:]:%d", dev_name, &gid_idx, ip, &port) != 4) return NULL;

    int ndev = 0;
    struct ibv_device **devs = ibv_get_device_list(&ndev);
    if (!devs) return NULL;
    struct ibv_device *dev = NULL;
    for (int i = 0; i < ndev; ++i) {
        if (strcmp(ibv_get_device_name(devs[i]), dev_name) == 0) {
            dev = devs[i];
            break;
        }
    }
    if (!dev) { ibv_free_device_list(devs); return NULL; }

    sioq_rdma_client_t *c = (sioq_rdma_client_t *)calloc(1, sizeof(*c));
    if (!c) { ibv_free_device_list(devs); return NULL; }
    c->ctx = ibv_open_device(dev);
    ibv_free_device_list(devs);
    if (!c->ctx) { free(c); return NULL; }
    c->pd = ibv_alloc_pd(c->ctx);
    c->cq = ibv_create_cq(c->ctx, 128, NULL, NULL, 0);

    /* Allocate internal page-aligned bounce buffer if caller didn't pass one or if reg_mr on WC fails */
    size_t reg_len = (bounce_bytes >= 65536) ? bounce_bytes : (4ULL * 1024ULL * 1024ULL);
    if (bounce_ptr && bounce_bytes >= 65536) {
        c->mr = ibv_reg_mr(c->pd, bounce_ptr, bounce_bytes, IBV_ACCESS_LOCAL_WRITE);
        if (c->mr) {
            c->local_buf = (uint8_t *)bounce_ptr;
            c->local_len = bounce_bytes;
            c->owned_buf = 0;
        }
    }
    if (!c->mr) {
        c->local_buf = (uint8_t *)aligned_alloc(65536, reg_len);
        if (!c->local_buf) goto fail;
        c->local_len = reg_len;
        c->owned_buf = 1;
        c->mr = ibv_reg_mr(c->pd, c->local_buf, reg_len, IBV_ACCESS_LOCAL_WRITE);
        if (!c->mr) goto fail;
    }

    struct ibv_qp_init_attr qia;
    memset(&qia, 0, sizeof(qia));
    qia.send_cq = c->cq;
    qia.recv_cq = c->cq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = 64;
    qia.cap.max_recv_wr = 8;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    c->qp = ibv_create_qp(c->pd, &qia);
    if (!c->qp) goto fail;

    struct ibv_port_attr pattr;
    union ibv_gid lgid;
    ibv_query_port(c->ctx, 1, &pattr);
    ibv_query_gid(c->ctx, 1, gid_idx, &lgid);

    struct sioq_qp_info loc, rem;
    memset(&loc, 0, sizeof(loc));
    loc.qpn = c->qp->qp_num;
    loc.psn = 0x514F09u;
    loc.rkey = c->mr->rkey;
    loc.lid = pattr.lid;
    loc.addr = (uint64_t)(uintptr_t)c->local_buf;
    loc.file_bytes = 0;
    memcpy(loc.gid, lgid.raw, 16);

    c->ctrl_fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, ip, &sa.sin_addr);
    int ok = 0;
    for (int t = 0; t < 30; ++t) {
        if (connect(c->ctrl_fd, (struct sockaddr *)&sa, sizeof(sa)) == 0) { ok = 1; break; }
        usleep(100000);
    }
    if (!ok) goto fail;
    if (write_full(c->ctrl_fd, &loc, sizeof(loc)) != 0 || read_full(c->ctrl_fd, &rem, sizeof(rem)) != 0) goto fail;
    if (qp_to_rts(c->qp, gid_idx, loc.psn, &rem) != 0) goto fail;

    c->rem_addr = rem.addr;
    c->rem_rkey = rem.rkey;
    c->rem_file_bytes = rem.file_bytes;
    if (out_file_bytes) *out_file_bytes = rem.file_bytes;
    return c;

fail:
    if (c->ctrl_fd > 0) close(c->ctrl_fd);
    if (c->qp) ibv_destroy_qp(c->qp);
    if (c->mr) ibv_dereg_mr(c->mr);
    if (c->owned_buf && c->local_buf) free(c->local_buf);
    if (c->cq) ibv_destroy_cq(c->cq);
    if (c->pd) ibv_dealloc_pd(c->pd);
    if (c->ctx) ibv_close_device(c->ctx);
    free(c);
    return NULL;
}

int sioq_rdma_read(void *handle, uint64_t remote_off, void *dst_ptr, size_t len) {
    sioq_rdma_client_t *c = (sioq_rdma_client_t *)handle;
    if (!c || !dst_ptr || len == 0 || remote_off + len > c->rem_file_bytes) return -1;

    uint8_t *dst = (uint8_t *)dst_ptr;
    int direct = (!c->owned_buf && dst >= c->local_buf && (size_t)(dst - c->local_buf) + len <= c->local_len);
    size_t done = 0;
    while (done < len) {
        size_t chunk = len - done;
        if (!direct && chunk > c->local_len) chunk = c->local_len;
        void *target = direct ? (void *)(dst + done) : (void *)c->local_buf;

        struct ibv_sge sge;
        sge.addr = (uint64_t)(uintptr_t)target;
        sge.length = (uint32_t)chunk;
        sge.lkey = c->mr->lkey;

        struct ibv_send_wr wr, *bad = NULL;
        memset(&wr, 0, sizeof(wr));
        wr.wr_id = 1;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_READ;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.wr.rdma.remote_addr = c->rem_addr + remote_off + done;
        wr.wr.rdma.rkey = c->rem_rkey;
        if (ibv_post_send(c->qp, &wr, &bad) != 0) return -2;

        struct ibv_wc wc;
        int n = 0;
        while ((n = ibv_poll_cq(c->cq, 1, &wc)) == 0) {}
        if (n < 0 || wc.status != IBV_WC_SUCCESS) return -3;
        if (!direct) memcpy(dst + done, c->local_buf, chunk);
        done += chunk;
    }
    return 0;
}

void sioq_rdma_close(void *handle) {
    sioq_rdma_client_t *c = (sioq_rdma_client_t *)handle;
    if (!c) return;
    if (c->ctrl_fd > 0) {
        uint8_t bye = 1;
        (void)write(c->ctrl_fd, &bye, 1);
        close(c->ctrl_fd);
    }
    if (c->qp) ibv_destroy_qp(c->qp);
    if (c->mr) ibv_dereg_mr(c->mr);
    if (c->owned_buf && c->local_buf) free(c->local_buf);
    if (c->cq) ibv_destroy_cq(c->cq);
    if (c->pd) ibv_dealloc_pd(c->pd);
    if (c->ctx) ibv_close_device(c->ctx);
    free(c);
}

#ifdef SIOQ_RDMA_SERVER_MAIN
int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <companion.sioq> <dev> <gid_idx> <tcp_port>\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    const char *dev_name = argv[2];
    int gid_idx = atoi(argv[3]);
    int port = atoi(argv[4]);

    int f = open(path, O_RDONLY);
    if (f < 0) { perror("open companion"); return 2; }
    struct stat st;
    if (fstat(f, &st) != 0 || st.st_size < 256) { perror("fstat"); return 3; }
    size_t fbytes = (size_t)st.st_size;
    /* Read into aligned RAM slab so ibv_reg_mr pins cleanly for 0-fault RDMA_READ */
    void *slab = NULL;
    if (posix_memalign(&slab, 65536, fbytes) != 0) { fprintf(stderr, "oom %zu\n", fbytes); return 4; }
    size_t got = 0;
    while (got < fbytes) {
        ssize_t r = pread(f, (uint8_t *)slab + got, fbytes - got, (off_t)got);
        if (r <= 0) break;
        got += (size_t)r;
    }
    close(f);
    if (got != fbytes) { fprintf(stderr, "short read %zu/%zu\n", got, fbytes); return 5; }

    int ndev = 0;
    struct ibv_device **devs = ibv_get_device_list(&ndev);
    struct ibv_device *dev = NULL;
    for (int i = 0; i < ndev; ++i) {
        if (strcmp(ibv_get_device_name(devs[i]), dev_name) == 0) { dev = devs[i]; break; }
    }
    if (!dev) { fprintf(stderr, "RDMA dev %s not found\n", dev_name); return 6; }
    struct ibv_context *ctx = ibv_open_device(dev);
    ibv_free_device_list(devs);
    struct ibv_pd *pd = ibv_alloc_pd(ctx);
    struct ibv_cq *cq = ibv_create_cq(ctx, 64, NULL, NULL, 0);
    struct ibv_mr *mr = ibv_reg_mr(pd, slab, fbytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ);
    if (!mr) { fprintf(stderr, "ibv_reg_mr failed for %.2f GiB\n", (double)fbytes / (1024.0 * 1024.0 * 1024.0)); return 7; }

    struct ibv_port_attr pattr;
    union ibv_gid lgid;
    ibv_query_port(ctx, 1, &pattr);
    ibv_query_gid(ctx, 1, gid_idx, &lgid);

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = INADDR_ANY;
    sa.sin_port = htons((uint16_t)port);
    if (bind(lfd, (struct sockaddr *)&sa, sizeof(sa)) < 0 || listen(lfd, 8) < 0) { perror("bind/listen"); return 8; }

    fprintf(stderr, "[sioq-rdma-server] serving %s (%.2f GiB) on %s gid=%d port=%d rkey=0x%x\n",
            path, (double)fbytes / (1024.0 * 1024.0 * 1024.0), dev_name, gid_idx, port, mr->rkey);
    fflush(stderr);

    for (;;) {
        int cfd = accept(lfd, NULL, NULL);
        if (cfd < 0) continue;
        struct ibv_qp_init_attr qia;
        memset(&qia, 0, sizeof(qia));
        qia.send_cq = cq;
        qia.recv_cq = cq;
        qia.qp_type = IBV_QPT_RC;
        qia.cap.max_send_wr = 16;
        qia.cap.max_recv_wr = 16;
        qia.cap.max_send_sge = 1;
        qia.cap.max_recv_sge = 1;
        struct ibv_qp *qp = ibv_create_qp(pd, &qia);

        struct sioq_qp_info loc, rem;
        memset(&loc, 0, sizeof(loc));
        loc.qpn = qp->qp_num;
        loc.psn = 0x514F01u;
        loc.rkey = mr->rkey;
        loc.lid = pattr.lid;
        loc.addr = (uint64_t)(uintptr_t)slab;
        loc.file_bytes = fbytes;
        memcpy(loc.gid, lgid.raw, 16);

        if (read_full(cfd, &rem, sizeof(rem)) == 0 && write_full(cfd, &loc, sizeof(loc)) == 0 &&
            qp_to_rts(qp, gid_idx, loc.psn, &rem) == 0) {
            fprintf(stderr, "[sioq-rdma-server] client connected qpn=%u (0%% CPU one-sided RDMA_READ active)\n", rem.qpn);
            fflush(stderr);
            uint8_t bye = 0;
            (void)read(cfd, &bye, 1);
            fprintf(stderr, "[sioq-rdma-server] client disconnected\n");
            fflush(stderr);
        }
        close(cfd);
        ibv_destroy_qp(qp);
    }
    return 0;
}
#endif
