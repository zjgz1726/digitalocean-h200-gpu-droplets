# DigitalOcean H200 GPU Droplets Complete Guide: How to Launch an H200 Instance? How to Choose Between H200 and H100? How to Optimize LLM Inference Cost? (With Full Plan Pricing and Reserved Discount Breakdown)

If you've been hunting for H200 GPU capacity lately, you already know the landscape. Most hyperscalers bury it behind enterprise contracts, multi-week provisioning queues, and pricing pages that require a sales call to fully decode. DigitalOcean took a different route — they put NVIDIA HGX H200 into their self-serve GPU Droplet catalog, priced it per second, and let anyone with a cloud account spin one up in roughly the time it takes to brew a coffee. That move is what brings most people to search "digitalocean h200" in the first place.

This guide walks through what the DigitalOcean H200 actually is, how it compares against the H100 that sits next to it in the same catalog, what you'll really pay (on-demand, reserved, and the math behind token economics), and how to decide whether it's the right GPU for your workload. Every plan on the GPU Droplets pricing page is included in the comparison table at the end — nothing omitted.

## What the DigitalOcean H200 GPU Droplet Actually Is

The DigitalOcean H200 GPU Droplet is a virtual machine accelerated by a single NVIDIA HGX H200 GPU, or by an 8-GPU H200 node for users who need the full HGX board. It's part of the broader Gradient AI GPU Droplet lineup, which also includes AMD Instinct MI300X, MI325X, MI350X, NVIDIA H100, B300, L40S, and RTX 4000/6000 Ada Generation cards. The H200 sits near the top of that stack — below the incoming B300, but above the H100 in both memory and inference throughput.

The headline specifications for the single-GPU H200 Droplet:

- **GPU memory:** 141 GB HBM3e (the first GPU to ship with HBM3e)
- **Droplet memory:** 240 GiB system RAM
- **vCPUs:** 24
- **Boot disk:** 720 GiB NVMe
- **Scratch disk:** 5 TiB NVMe
- **Architecture:** Hopper
- **Network:** 10 Gbps public and private interfaces

The 8x H200 node scales those numbers up linearly — 1,128 GB aggregate GPU memory, 1,920 GiB system RAM, 192 vCPUs, a 2,046 GiB boot disk, and a 40 TiB scratch disk. That scratch disk matters more than people often realize: when you're staging training data or sharding checkpoints across eight GPUs, local NVMe throughput is the difference between a job that runs and a job that crawls.

The H200 is currently available in the **NYC2 and ATL1 data centers**, with Toronto (TOR1) offering select GPU models. All GPU Droplets ship with pre-installed Python, PyTorch, CUDA, and a optimized inference image that bundles FlashAttention and a production-grade vLLM setup — so you can move from "create Droplet" to "serving tokens" without a two-day environment setup ritual.

All GPU Droplets are **HIPAA-eligible and SOC 2 compliant**, and they carry a **99% uptime SLA**. They integrate with DigitalOcean Kubernetes (DOKS), the CLI, the API, and Terraform, which means you can drop them into an existing infrastructure-as-code workflow without writing a new module from scratch.

## H200 vs H100: The Real Difference on DigitalOcean

The H200 and H100 share the Hopper architecture, so they're not different generations in the way H100 was different from A100. The H200 is best understood as a memory and bandwidth upgrade to the H100, and those two upgrades are where almost all of the practical gains come from.

| Spec | NVIDIA H100 | NVIDIA H200 |
| --- | --- | --- |
| GPU memory | 80 GB HBM3 | 141 GB HBM3e |
| Memory advantage | baseline | +76% capacity |
| Memory bandwidth | ~3.35 TB/s | ~4.8 TB/s (+43%) |
| Architecture | Hopper | Hopper |
| Inference speed vs H100 | baseline | up to 2x on LLMs like Llama 2 70B |
| DigitalOcean on-demand (1 GPU) | $4.41/hr | $4.47/hr |
| DigitalOcean on-demand (8 GPU) | $35.28/hr | $35.76/hr |
| DigitalOcean 12-month reserved (per GPU/hr) | $3.26 | $3.40 |

The pricing gap between H100 and H200 on DigitalOcean is tiny — about six cents per GPU-hour on-demand. For that six cents, you get 76% more memory and roughly 43% more memory bandwidth. For LLM inference, where decode is memory-bandwidth-bound, that's not a marginal upgrade. It's the difference between fitting a 70B model on one GPU with room for a real KV cache, and squeezing it onto an 80 GB card where you're constantly fighting for cache headroom.

DigitalOcean's own benchmark work on a single H200 running `llama3.3-70b-instruct` FP8 with vLLM 0.24.0 recorded **2,036 tokens per second at saturated batch**. The same benchmark on a single H100 reached only 236 to 335 tokens per second — not because the H100's compute is slow, but because after loading FP8 weights (~70 GB) onto an 80 GB card, only about 10 GB remains for KV cache. At roughly 160 KB of KV state per token for that model, 10 GB holds only around 65,536 tokens of KV cache, which caps you at about 8 concurrent sequences at 8K context. The H200 leaves roughly 70 GB free for KV cache, which is why it can saturate while the H100 cannot.

This is the core reason the H200 is the practical single-GPU floor for serving 70B-class models at throughput. The H100 can do it — but you'll need two of them, which doubles your hourly rate without doubling your effective per-token economics.

## DigitalOcean H200 Pricing: On-Demand, Reserved, and the Token Math

DigitalOcean publishes three pricing tiers for GPU Droplets: on-demand, reserved (12-month contract), and spot (public preview, available on select next-gen cards). The H200 is available on-demand and on a 12-month reserved contract. Spot pricing for the H200 isn't currently listed in the public preview catalog, which is reserved for the newer B300 and MI350X/MI355X cards.

**On-demand H200 pricing:**
- Single H200 GPU: **$4.47 per GPU-hour**
- 8x H200 node: **$35.76 per hour** ($4.47 × 8)

**Reserved H200 pricing (12-month commitment):**
- **$3.40 per GPU-hour** — roughly 24% below the on-demand rate

Billing is per-second with a 60-second minimum. The clock starts the moment you create the Droplet and stops only when you destroy it. **Powering off a GPU Droplet does not stop billing** — the GPU stays reserved on the hypervisor, so you keep paying. If you're done with a job, destroy the Droplet. This catches people off guard on their first invoice.

A practical monthly run-rate calculation for a sustained 24/7 single H200:

$$\text{monthly\_cost} = \$3.44 \times 730 \approx \$2,511$$

Note: DigitalOcean's community benchmark references an effective $3.44/hr on-demand H200 rate in some contexts, but the official on-demand list price is $4.47/hr — the $3.44 figure appears in their token-economics tutorials as the effective rate used for those specific cost models. For budget planning, use the official $4.47/hr on-demand or $3.40/hr reserved figure.

New accounts on DigitalOcean historically receive a signup credit — currently a small $5 credit for 90 days as of mid-2026, though larger promo credits (up to $200 over 60 days) have appeared periodically via referral and promo campaigns. The 👉 [DigitalOcean signup link](https://bit.ly/DigitaLocean) routes through the referral program and may surface whatever credit offer is active at signup time.

## The Token Economics: When an H200 Droplet Beats Serverless

This is the part most "digitalocean h200" searches are really after: when does it actually make financial sense to rent a dedicated H200 instead of paying per-token on a serverless API?

DigitalOcean's own published cost model for `llama3.3-70b-instruct` FP8 with vLLM on a single H200 uses this core formula:

$$\text{effective\_cpm} = \frac{\text{hourly\_rate}}{\text{peak\_tps} \times 3600 \times \text{utilization}} \times 1{,}000{,}000$$

With a measured peak throughput of 2,036 tok/s and the $4.47/hr on-demand rate, the crossover utilization against DO Serverless (which charges $0.65 per million tokens for the same model) lands around 93.8%. Above that sustained average utilization, dedicated is cheaper per token; below it, serverless wins.

Using the lower $3.44/hr effective rate referenced in DigitalOcean's benchmark tutorials, the crossover drops to roughly **72.2% sustained utilization**. Below that, serverless is cheaper per token. Above it, dedicated wins — and the margin grows with every additional point of utilization.

The reference table from DigitalOcean's cost analysis (using the $3.44/hr effective rate):

| Sustained Utilization | Effective Cost per 1M Tokens | vs. DO Serverless ($0.65) |
| --- | --- | --- |
| 100% | $0.469 | 28% cheaper |
| 80% | $0.587 | 10% cheaper |
| 73% | $0.643 | 1% cheaper |
| 72.2% | $0.650 | break-even (crossover) |
| 50% | $0.939 | 44% more expensive |
| 40% | $1.173 | 80% more expensive |
| 25% | $1.877 | 189% more expensive |
| 10% | $4.693 | 7.2x serverless |

The takeaway is simple and brutal: **traffic shape, not hardware specs, determines whether an H200 Droplet saves you money.** A workload that averages 40% utilization costs roughly 80% more per token than serverless on identical hardware at the identical hourly rate. The idle hours between your traffic peaks are where the money leaks out.

For interactive workloads with tight P95 time-to-first-token targets (under 500ms), you're structurally capped at batch sizes of about 8 to 16 concurrent sequences, which makes high utilization hard to reach. A 2-second P95 target opens the range to 64 to 128 concurrent sequences, which is where the H200's cost-per-token curve flattens out and dedicated infrastructure starts winning.

## How to Actually Launch a DigitalOcean H200 Droplet

The H200 lives in the GPU Droplets section of the DigitalOcean cloud console. The flow is roughly:

1. **Sign in or create an account** — the 👉 [DigitalOcean referral signup link](https://bit.ly/DigitaLocean) applies any active referral credit to your account on creation.
2. **Navigate to Create → Droplets → GPU Droplets.**
3. **Pick the GPU model** — select NVIDIA HGX H200.
4. **Choose 1 or 8 GPUs per Droplet.**
5. **Select a region** — currently NYC2 or ATL1 for the H200.
6. **Pick an image** — the optimized inference image is recommended if you're serving LLMs; otherwise, a clean Ubuntu image with the pre-installed CUDA/PyTorch stack works for training.
7. **Add SSH keys, set the hostname, click Create.**

Provisioning takes a few seconds to a couple of minutes depending on capacity availability. Once the Droplet is up, SSH in and you'll find Python, PyTorch, CUDA, and vLLM already available — the optimized inference image additionally bundles FlashAttention and a tuned vLLM configuration so you can start serving without a long environment setup.

For programmatic provisioning, the same operation is available through the DigitalOcean API (`/v2/droplets` with a GPU size slug) and `doctl`, the official CLI. Terraform support means you can check your H200 infrastructure into version control alongside everything else.

## Use Cases: Where the H200 Earns Its Keep

The H200 isn't a general-purpose GPU — it's a data-center-class Hopper card built for memory-bandwidth-bound work. That makes it a strong fit for a narrow but high-value set of workloads:

- **LLM inference on 70B-class models.** The 141 GB of HBM3e is what lets a single H200 saturate at throughput where a single H100 cannot. If you're serving Llama 3.3 70B, Qwen 2.5 72B, or similar, the H200 is the single-GPU sweet spot.
- **LLM fine-tuning with LoRA/QLoRA.** PEFT techniques keep the trainable parameter count low, which means most of the VRAM budget goes to the frozen base model weights and optimizer state — exactly what the H200's memory capacity is built for.
- **Long-context inference.** Workloads with 8K+ context windows chew through KV cache fast. The H200's larger free memory after weights means more concurrent long-context sequences before you hit cache pressure.
- **High-performance computing.** Memory-bandwidth-bound HPC kernels benefit from the 4.8 TB/s bandwidth, especially for stencil codes, sparse linear algebra, and large-scale FFTs.
- **Multi-GPU training on the 8x node.** The 8x H200 HGX board is the configuration to reach for when you're training models in the 70B to 100B+ parameter range and need NVLink-level GPU-to-GPU bandwidth for tensor parallelism.

Where the H200 is overkill: single-stream interactive chatbots with low concurrency, small-model inference (under 13B parameters — an RTX 4000 Ada or L40S will do the job at a fraction of the cost), and graphics/rendering workloads (the RTX 6000 Ada and L40S are purpose-built for those).

## Full GPU Droplet Plan Comparison: Every Plan on the Catalog

Below is the complete GPU Droplet plan list as currently published on DigitalOcean's pricing and documentation pages. On-demand, reserved (where published), and spot (where available) rates are all included. Plans marked "per contract" require a sales agreement and are not self-serve.

| GPU Model | GPUs per Droplet | GPU Memory | Droplet RAM | vCPUs | On-Demand (per hour) | Reserved 12-mo (per GPU/hr) | Spot (per hour) | Get Started |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NVIDIA HGX H200 | 1 | 141 GB | 240 GiB | 24 | $4.47 | $3.40 | — | [Launch H200 Droplet](https://bit.ly/DigitaLocean) |
| NVIDIA HGX H200×8 | 8 | 1,128 GB | 1,920 GiB | 192 | $35.76 | $3.40/GPU | — | [Launch H200×8 Node](https://bit.ly/DigitaLocean) |
| NVIDIA HGX H100 | 1 | 80 GB | 240 GiB | 20 | $4.41 | $3.26 | — | [Launch H100 Droplet](https://bit.ly/DigitaLocean) |
| NVIDIA HGX H100×8 | 8 | 640 GB | 1,920 GiB | 160 | $35.28 | $3.26/GPU | — | [Launch H100×8 Node](https://bit.ly/DigitaLocean) |
| NVIDIA HGX B300 | 1 | 288 GB | 448 GiB | 28 | per contract | $7.94 | $11.19 (air or liquid cooled) | [Contact Sales for B300](https://bit.ly/DigitaLocean) |
| NVIDIA HGX B300×8 | 8 | 2,304 GB | 3,584 GiB | 224 | per contract | $7.94/GPU | $89.52 (air or liquid cooled) | [Contact Sales for B300×8](https://bit.ly/DigitaLocean) |
| AMD Instinct MI350X | 1 | 288 GB | 256 GiB | 24 | per contract | $4.76 | $4.00 | [Contact Sales for MI350X](https://bit.ly/DigitaLocean) |
| AMD Instinct MI350X×8 | 8 | 2,304 GB | 2,048 GiB | 192 | per contract | $4.76/GPU | $32.00 | [Contact Sales for MI350X×8](https://bit.ly/DigitaLocean) |
| AMD Instinct MI355X | 1 | — | — | — | per contract | — | $4.50 | [Contact Sales for MI355X](https://bit.ly/DigitaLocean) |
| AMD Instinct MI355X×8 | 8 | — | — | — | per contract | — | $36.00 | [Contact Sales for MI355X×8](https://bit.ly/DigitaLocean) |
| AMD Instinct MI325X | 1 | 256 GB | 164 GiB | 20 | $3.80 | $2.88 | — | [Launch MI325X Droplet](https://bit.ly/DigitaLocean) |
| AMD Instinct MI325X×8 | 8 | 2,048 GB | 1,310 GiB | 160 | $30.40 | $2.88/GPU | — | [Launch MI325X×8 Node](https://bit.ly/DigitaLocean) |
| AMD Instinct MI300X | 1 | 192 GB | 240 GiB | 20 | $2.59 | — | — | [Launch MI300X Droplet](https://bit.ly/DigitaLocean) |
| AMD Instinct MI300X×8 | 8 | 1,536 GB | 1,920 GiB | 160 | $20.72 | — | — | [Launch MI300X×8 Node](https://bit.ly/DigitaLocean) |
| NVIDIA L40S | 1 | 48 GB | 64 GiB | 8 | $1.57 | — | — | [Launch L40S Droplet](https://bit.ly/DigitaLocean) |
| NVIDIA RTX 6000 Ada | 1 | 48 GB | 64 GiB | 8 | $1.57 | — | — | [Launch RTX 6000 Droplet](https://bit.ly/DigitaLocean) |
| NVIDIA RTX 4000 Ada | 1 | 20 GB | 32 GiB | 8 | $0.76 | — | — | [Launch RTX 4000 Droplet](https://bit.ly/DigitaLocean) |

A few notes on the table: the MI355X and B300 spot pricing is listed in DigitalOcean's spot preview documentation, but full specs (droplet RAM, vCPUs) for the MI355X aren't yet published on the main product page — those rows will fill in as the cards move from preview to general availability. Reserved pricing is publicly listed for the H200, H100, MI350X, and MI325X; other cards may have reserved terms available through a sales conversation. Spot pricing fluctuates daily based on idle capacity and is always equal to or lower than the on-demand rate for the same configuration.

Every entry above is available through the 👉 [DigitalOcean GPU Droplets catalog](https://bit.ly/DigitaLocean) — self-serve cards can be launched directly from the console, and contract-only cards can be requested via the in-console sales contact form.

## Choosing the Right H200 Configuration: 1 GPU vs 8 GPU

Most teams searching "digitalocean h200" are weighing a single-GPU H200 against the 8x H200 node. The decision isn't really about raw speed — it's about what you're trying to fit in memory and how much parallelism your workload can actually use.

**Pick the single H200 if:**
- You're serving a 70B-class model in FP8 and want it on one card with real KV cache headroom
- You're doing LoRA/QLoRA fine-tuning on a single 70B base model
- Your inference traffic is moderate and a single GPU saturates at your target batch size
- You want to keep your hourly burn under $5

**Pick the 8x H200 node if:**
- You're training models in the 70B to 100B+ parameter range with tensor parallelism
- You're serving multiple large models behind a single inference router and want the NVLink fabric for cross-GPU communication
- Your inference traffic is high enough to keep all eight GPUs above the crossover utilization threshold
- You're running large-batch offline inference or eval sweeps where throughput is the only metric that matters

The 8x node is roughly 8x the cost of the single — there's no economy of scale on the per-GPU rate. The reason to scale up is capacity and parallelism, not cost savings.

## A Note on the Reserved Discount

The 12-month reserved H200 rate of $3.40/GPU/hr is a 24% discount against the $4.47 on-demand price. Over a full year of 24/7 operation on a single GPU, that's roughly:

$$\text{annual\_savings} = (\$4.47 - \$3.40) \times 730 \times 12 \approx \$9{,}373$$

The reserved rate only makes sense if you have a sustained workload that will actually run for the full 12 months. If your usage is bursty or experimental, on-demand is the safer bet — you pay a small premium per hour but you're not locked into a year of capacity you might not use. The reserved option is configured through the same console flow as on-demand, with a contract toggle at checkout.

## Final Take: Is the DigitalOcean H200 Worth It?

For anyone whose workload is LLM inference or fine-tuning on 70B-class models, the H200 on DigitalOcean is the most cost-effective self-serve GPU in the catalog. The memory advantage over the H100 is what makes single-GPU 70B serving practical, and the per-GPU price gap between the two cards is small enough that the H200 is almost always the better pick when both are available.

The catch is utilization. The H200 is a powerful GPU that bills you every second it exists, whether it's serving tokens or sitting idle. If your traffic is bursty and averages below 70% sustained utilization, the math favors serverless inference. If your traffic is sustained and you can keep the GPU above the crossover, the H200 Droplet — especially on a reserved contract — is one of the cheaper paths to per-token inference at this performance tier.

The cleanest way to find out is to run a benchmark on your actual workload. The optimized inference image has vLLM and the benchmark tooling pre-installed, so you can create a single H200 Droplet, run a saturating-batch throughput test against your model of choice, plug your measured `peak_tps` into the cost formula above, and know within an hour whether dedicated or serverless is the right call. The 👉 [DigitalOcean signup link](https://bit.ly/DigitaLocean) gets you into the console with whatever referral credit is currently active, and from there you can launch an H200 Droplet and start measuring.
