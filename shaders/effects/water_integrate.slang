struct ChannelData {
    uint4 dimensions; // lanes, ages, stair count, previous-position mode
    float4 bed;       // first Z, tread run, riser height, tailrace floor
    float4 timing;    // playback seconds, rewind seconds, maximum parcel age
    float4x4 model;
};

[[vk::binding(0, 0)]] StructuredBuffer<ChannelData> channel;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> parcels;

static const float TAU = 6.28318530718;

inline float floorHeight(ChannelData ch, float z) {
    float level = clamp(floor((z - ch.bed.x) / ch.bed.y), 0.0, float(ch.dimensions.z));
    return ch.bed.w + (float(ch.dimensions.z) - level) * ch.bed.z;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    ChannelData ch = channel[0];
    uint2 cell = dispatchThreadID.xy;
    if (any(cell >= ch.dimensions.xy)) return;
    float lane = 2.0 * float(cell.x) / float(ch.dimensions.x - 1u) - 1.0;
    float age = ch.timing.z * float(cell.y) / float(ch.dimensions.y - 1u);
    // Wave phases are periodic across the CPU clock's 256-second wrap.
    float emitted = (ch.timing.x - age) * TAU / 256.0;
    float pulse = sin(emitted * 77.0 + lane * 5.0) + 0.46 * sin(emitted * 189.0 - lane * 9.3);
    float finish = max(0.0, age - ch.timing.y);
    float z = ch.bed.x - 0.105;
    float y = floorHeight(ch, z) + 0.085;
    float vy = 0.0;
    float speed = 1.98 + 0.045 * pulse + 0.08 * (1.0 - lane * lane);
    float foam = 0.0;
    float impactAge = 10.0;
    static const float stepTime = 1.0 / 90.0;
    int steps = int(ceil(finish / stepTime));
    for (int i = 0; i < steps; ++i) {
        float dt = min(stepTime, finish - float(i) * stepTime);
        z += speed * dt;
        y += (vy - 0.5 * 9.81 * dt) * dt;
        vy -= 9.81 * dt;
        float h = floorHeight(ch, z) + 0.065;
        if (y <= h) {
            if (vy < -1.5) {
                foam = min(1.0, -vy * 0.32);
                impactAge = 0.0;
            }
            y = h;
            vy = 0.0;
        }
        impactAge += dt;
    }
    foam *= exp(-impactAge * 3.8);
    float tail = smoothstep(ch.bed.x + float(ch.dimensions.z) * ch.bed.y, ch.bed.x + float(ch.dimensions.z) * ch.bed.y + 2.0, z);
    float pool = smoothstep(ch.bed.x + float(ch.dimensions.z) * ch.bed.y + 0.57, ch.timing.w - 0.5, z);
    float x = lane * (1.05 + 0.31 * tail + 0.048 * sin(z * 3.0 + lane * 4.0));
    x += 0.042 * sin(emitted * 129.0 + z * 1.6 + lane * 7.0) * (1.0 - 0.55 * abs(lane));
    float streak = 0.5 + 0.5 * sin(lane * 31.0 + pulse * 2.0 + sin(z * 3.0 - lane * 11.0));
    y += 0.022 * pulse + 0.017 * sin(lane * 28.0 + emitted * 173.0) + foam * (0.025 + 0.052 * streak);
    // Spread into the receiving channel; its outlet fixes the terminal section.
    x = lerp(x, lane * 1.64, pool);
    z = lerp(z, ch.bed.x - 0.105 + (ch.timing.w - ch.bed.x + 0.105) * finish / ch.timing.z, pool);
    y = lerp(y, ch.bed.w + 0.07 + 0.009 * sin(emitted * 141.0 + lane * 9.0), pool);
    float3 pos = float3(x, y, z);
    float validPrevious = age >= ch.timing.y ? 1.0 : 0.0;
    parcels[cell.y * ch.dimensions.x + cell.x] = ch.dimensions.w != 0u
        ? float4(mul(ch.model, float4(pos, 1.0)).xyz, validPrevious)
        : float4(pos, foam * (0.25 + 0.75 * streak));
}
