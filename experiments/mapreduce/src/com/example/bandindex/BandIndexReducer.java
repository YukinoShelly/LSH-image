package com.example.bandindex;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Reducer;

/**
 * LSH 建桶的 Reduce 端：把同一个桶（同一 bandKey）的图 id 写成 posting list。
 *
 * 输出一行一个桶：{@code bandKey<TAB>id1,id2,...}，id 在桶内升序。
 * 桶大小就是 posting list 的长度——B-5/E8 的倾斜分析要的正是这个分布，
 * 所以这里不截断、不丢成员（截断是 B-5 的 `SkewPolicy`，不在建索引这一层做）。
 *
 * 用 {@code StringBuilder} 直接拼而不是反复 {@code Text.set(String)}：
 * S 档 SimHash 的最大桶只有 162 个成员（E8/bucket_stats 实测），
 * 一次拼好再写省掉每次 append 的 UTF-8 转换；对长尾桶（MinHash 最大 3,712）
 * 也不会触发多次扩容以外的问题。
 */
public class BandIndexReducer
        extends Reducer<LongWritable, LongWritable, LongWritable, Text> {

    private final Text outValue = new Text();

    @Override
    protected void reduce(LongWritable key, Iterable<LongWritable> values, Context context)
            throws IOException, InterruptedException {
        List<Long> ids = new ArrayList<Long>();
        for (LongWritable value : values) {
            ids.add(Long.valueOf(value.get()));
        }
        Collections.sort(ids);
        StringBuilder builder = new StringBuilder(ids.size() * 9);
        for (int position = 0; position < ids.size(); position++) {
            if (position > 0) {
                builder.append(',');
            }
            builder.append(ids.get(position));
        }
        outValue.set(builder.toString());
        context.getCounter(BandIndex.BandCounters.BUCKETS_WRITTEN).increment(1);
        context.write(key, outValue);
    }
}
