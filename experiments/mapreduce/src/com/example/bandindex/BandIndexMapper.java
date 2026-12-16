package com.example.bandindex;

import java.io.IOException;

import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;

/**
 * LSH 建桶的 Map 端 —— 课程实验 1 的 InvertedIndexMapper 改写（E12）。
 *
 * 与原版的差别只有两处，对应手册 E12 的叙事「只需把 Mapper 改为输出
 * {@code <bandKey, imgId>}」：
 *
 *   1. 输入不是自然语言文本，而是 B-3 产出的 {@code (band_key, id)} 两列 TSV
 *      （每行 {@code bandKey<TAB>imageId}），所以不需要五步清洗，直接切一行；
 *   2. 输出键用 {@code LongWritable} 而不是 {@code Text}。手册附录 B 第 1 条明确
 *      要求桶键是整数（字符串哈希随进程变化），{@code (b << R) | code} 正好放进
 *      long；键保持整数也让 MR 的 sort/partition 与 Spark 的 range-partition 可比。
 *
 * 也就是说 Mapper 不重算签名：签名与分带是 A 的纯函数（{@code lsh/}），
 * 这里只负责把「同一桶的图 id」聚到一起——这正是倒排索引的 map 端。
 */
public class BandIndexMapper extends Mapper<LongWritable, Text, LongWritable, LongWritable> {

    private final LongWritable outKey = new LongWritable();
    private final LongWritable outValue = new LongWritable();

    @Override
    protected void map(LongWritable offset, Text value, Context context)
            throws IOException, InterruptedException {
        String line = value.toString().trim();
        if (line.isEmpty() || line.charAt(0) == '#') {
            return;                                  // 空行与注释行不计入
        }
        int tab = line.indexOf('\t');
        if (tab <= 0 || tab == line.length() - 1) {
            context.getCounter(BandIndex.BandCounters.MALFORMED_LINES).increment(1);
            return;
        }
        try {
            outKey.set(Long.parseLong(line.substring(0, tab).trim()));
            outValue.set(Long.parseLong(line.substring(tab + 1).trim()));
        } catch (NumberFormatException exc) {
            context.getCounter(BandIndex.BandCounters.MALFORMED_LINES).increment(1);
            return;
        }
        context.getCounter(BandIndex.BandCounters.PAIRS_EMITTED).increment(1);
        context.write(outKey, outValue);
    }
}
